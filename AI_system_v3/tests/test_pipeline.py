import copy
import json
from types import SimpleNamespace

import pytest
import torch
from meikural_v3.common import file_hash
from meikural_v3.external import classification_report
from meikural_v3.policy import binary_metrics, bounds, decision
from meikural_v3.sampling import parent_batches
from meikural_v3.task_evaluation import event_f1
from meikural_v3.training import supervised_contrastive
from torch import nn


def test_default_recipe_has_positive_negative_gradients_and_parent_coverage(cfg):
    groups = {
        str(i): [{"label_id": label}]
        for i, label in enumerate(["a", "a", "b", "b", "singleton", "c", "c"])
    }
    batches, occurrences = parent_batches(groups, cfg["train_groups_per_step"], 2026)
    assert set(occurrences) == set(groups)
    assert batches == parent_batches(groups, cfg["train_groups_per_step"], 2026)[0]
    active = 0
    for batch in batches:
        assert len(set(batch)) == len(batch)
        labels = torch.tensor([ord(groups[k][0]["label_id"][0]) for k in batch])
        z = torch.randn(len(batch), 8, requires_grad=True)
        loss = supervised_contrastive(z, labels, parents=batch)
        loss.backward()
        assert torch.isfinite(z.grad).all()
        if loss > 0:
            assert z.grad.abs().sum() > 0
            active += 1
    assert active
    with pytest.raises(ValueError, match="four"):
        parent_batches(groups, 2, 2026)


def test_same_parent_is_not_a_contrastive_positive():
    z = torch.randn(4, 8, requires_grad=True)
    loss = supervised_contrastive(
        z, torch.tensor([0, 0, 1, 1]), parents=["a", "a", "b", "b"]
    )
    assert loss == 0


def test_complete_roster_metrics_failures_and_unknown_scope():
    rows = [
        {"truth": "c", "logits": [3.0, 2.0, 1.0, 0.0]},
        {"truth": "unseen", "logits": [4.0, 3.0, 2.0, 1.0]},
    ]
    report = classification_report(
        rows, list("abcd"), [{"truth": "a", "error": "decode"}]
    )
    assert (
        report["groups"] == 3
        and report["known_groups"] == 2
        and report["unknown_groups"] == 1
    )
    assert report["top1"] == 0 and report["top3"] == 0.5
    assert report["per_class"]["a"]["groups"] == 1


def test_external_predictions_receive_audio_only_and_resume(cfg, monkeypatch):
    from meikural_v3 import external
    from meikural_v3.common import output

    path = output(cfg) / "input.wav"
    path.write_bytes(b"opaque audio fixture")
    manifest = {
        "identity": "manifest",
        "registry_identity": "registry",
        "scope": "external_development",
        "rows": [
            {
                "inventory_id": "opaque",
                "source_path": str(path),
                "file_checksum": file_hash(path),
                "evidence_group": "parent",
                "truth": "c",
            }
        ],
    }
    monkeypatch.setattr(external, "freeze_handpicked", lambda c: manifest)
    monkeypatch.setattr(
        external,
        "load",
        lambda *a: (
            [],
            {
                "identity": "release",
                "registry_identity": "registry",
                "feature_protocol": "protocol",
                "labels": list("abcd"),
            },
        ),
    )
    monkeypatch.setattr(external, "Registry", lambda c: None)
    monkeypatch.setattr(
        external, "Features", lambda *a: SimpleNamespace(protocol="protocol")
    )
    calls = []

    def predict(models, extractor, audio, device):
        calls.append(audio)
        assert audio == path
        return [0.0, 1.0, 3.0, 2.0]

    monkeypatch.setattr(external, "predict_audio", predict)
    report = external.evaluate_handpicked(cfg)
    assert (
        report["top1"] == 1
        and report["candidate_count"] == 4
        and report["learning_allowed"] is False
    )
    assert external.evaluate_handpicked(cfg) == report and len(calls) == 1
    receipt = next((output(cfg) / "external").glob("**/predictions/*.json"))
    damaged = json.loads(receipt.read_text())
    damaged["logits"][0] = 999
    receipt.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="Frozen artifact"):
        external.evaluate_handpicked(cfg)


def test_known_unknown_ranking_ties_and_conservative_bounds():
    assert binary_metrics([0, 1], [0.0, 1.0])["auroc"] == 1
    tied = binary_metrics([0, 1, 0, 1], [1.0, 1.0, 1.0, 1.0])
    assert tied["auroc"] == 0.5 and tied["average_precision"] == 0.5
    assert binary_metrics([0, 0], [1.0, 2.0])["auroc"] is None
    assert bounds(9, 9)["lower"] < 0.9
    assert bounds(0, 7)["upper"] > 0.1


def test_acceptance_requires_audit_and_support():
    ranking = [
        {"concept_id": "a", "comparative_score": 0.99, "training_parent_groups": 4}
    ]
    policy = {"score_cutoff": 0.9, "novelty_cutoff": 0.2, "minimum_support": 3}
    assert decision(ranking, 0.1, policy)["accepted_identity"] is None
    assert decision(ranking, 0.8, policy)["state"] == "unfamiliar_candidate"
    assert (
        decision(ranking, 0.1, policy, {"acceptance_enabled": True})[
            "accepted_identity"
        ]
        == "a"
    )
    ranking[0]["training_parent_groups"] = 1
    assert (
        decision(ranking, 0.1, policy, {"acceptance_enabled": True})[
            "accepted_identity"
        ]
        is None
    )


def test_boundary_event_matching_is_one_to_one():
    result = event_f1([1.0, 1.1, 10.0], [1.2, 11.0], 3.0)
    assert result["matched"] == 2 and result["f1"] == 0.8


def test_policy_fit_and_independent_audit_do_not_enable_sparse_acceptance(
    cfg, monkeypatch
):
    from meikural_v3 import policy

    extractor = SimpleNamespace(
        registry=SimpleNamespace(
            summary=lambda: {"training_parent_support": {"a": 4, "b": 4}}
        )
    )
    resources = (
        [],
        {"identity": "release", "labels": ["a", "b"]},
        extractor,
        {},
        {},
        {"release": "release"},
        {},
    )
    monkeypatch.setattr(policy, "_resources", lambda c: resources)

    def rows(c, roles, r):
        prefix = roles[0]
        return [
            {
                "group": prefix + str(i),
                "truth": "a",
                "logits": [10.0, 0.0],
                "novelty": 0.1,
            }
            for i in range(4)
        ] + [
            {
                "group": prefix + "unknown",
                "truth": "unseen",
                "logits": [10.0, 0.0],
                "novelty": 0.9,
            }
        ]

    monkeypatch.setattr(policy, "policy_rows", rows)
    fitted = policy.fit_policy(cfg)
    assert fitted["selection_metrics"]["known_coverage"] == 1
    audit = policy.evaluate_open_world(cfg, audit=True)
    assert (
        audit["ranking_metrics"]["auroc"] == 1 and audit["acceptance_enabled"] is False
    )
    monkeypatch.setattr(
        policy, "policy_rows", lambda *a: rows(cfg, ("policy_validation",), resources)
    )
    with pytest.raises(ValueError, match="fitting groups"):
        policy.evaluate_open_world(cfg, audit=True)


def test_phrase_proposals_keep_gaps_and_bound_maximum_duration():
    from meikural_v3.model import phrase_groups

    times = torch.tensor([0.02, 1.0, 2.0, 3.0, 4.0, 40.0, 41.0, 42.0])
    groups = phrase_groups(
        times, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert groups.tolist() == list(range(8))
    dense = (torch.arange(1000) + 0.5) / 25
    result = phrase_groups(dense, torch.zeros(1000))
    assert result.max() == 1


def test_disabled_streams_cannot_change_predictions(cfg, item):
    from meikural_v3.model import Hierarchy

    c = dict(cfg["perception"], streams=[True, False, False])
    model = Hierarchy(c, 2).eval()
    changed = copy.deepcopy(item)
    changed["melody"] *= 50
    changed["rhythm"] *= -100
    with torch.inference_mode():
        a, b = model([item])["logits"], model([changed])["logits"]
    torch.testing.assert_close(a, b)


def test_task_metrics_exclude_missing_targets_and_do_not_certify_one_parent(
    cfg, monkeypatch
):
    from meikural_v3 import task_evaluation as tasks

    cfg["reviewed_annotations_sha256"] = "reviewed"
    row = {"role": "release_audit", "evidence_group": "one", "file_checksum": "hash"}
    registry = SimpleNamespace(by_id={"source": row})
    monkeypatch.setattr(tasks, "Registry", lambda c: registry)
    targets = [
        {"kind": "section", "label": "alap", "start_s": 0.0, "end_s": 0.08},
        {"kind": "role", "label": "theka", "value": 1.0, "start_s": 0.0, "end_s": 0.16},
    ]
    monkeypatch.setattr(tasks, "load_annotations", lambda *a: {"source": targets})
    fields = {
        "time_s": torch.tensor([0.02, 0.06, 0.10, 0.14]),
        "section_logits": torch.zeros(4, 8),
        "role_logits": torch.zeros(4, 10),
        "boundary_logits": torch.zeros(4, 2),
        "rhythm": torch.zeros(4, 6),
        "quality": torch.zeros(4, 5),
    }
    fields["section_logits"][:, 0] = 3.0
    fields["role_logits"][:, 8] = 3.0
    monkeypatch.setattr(
        tasks,
        "load",
        lambda *a, **kw: ([lambda windows: fields], {"identity": "release"}),
    )
    features = SimpleNamespace(
        receipt_path=lambda x: x, load=lambda *a: ([], {"duration_s": 0.16})
    )
    monkeypatch.setattr(tasks, "Features", lambda *a: features)
    result = tasks.evaluate_tasks(cfg, "release_audit")
    assert (
        result["section_macro_recall"] == 1
        and sum(map(sum, result["section_confusion"])) == 2
    )
    assert result["binary_f1"]["role:theka"]["f1"] == 1
    assert result["named_roles_validated"]["theka"] is False


def test_pipeline_is_plan_only_without_execute(cfg, monkeypatch):
    from meikural_v3 import planning
    from meikural_v3.common import output

    path = output(cfg) / "config.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        planning.subprocess,
        "run",
        lambda *a, **k: pytest.fail("Planning launched a process"),
    )
    report = planning.pipeline(path, "all")
    assert report["execute"] is False
    assert any("train-novelty" in command for command in report["commands"])


def test_pilot_keeps_all_concepts_including_singletons_without_validation_examples(
    cfg, monkeypatch
):
    from meikural_v3 import planning
    from meikural_v3.common import ROOT, digest

    cfg = dict(cfg, artifact_root=cfg["artifact_root"] + "/planner")
    rows = [
        {
            "inventory_id": str(i),
            "evidence_group": str(i),
            "role": role,
            "label_id": label,
        }
        for i, (role, label) in enumerate(
            [
                ("fit", "a"),
                ("fit", "a"),
                ("fit", "b"),
                ("fit", "singleton"),
                ("selection", "a"),
                ("calibration_fit", "a"),
                ("development_unknown", "unseen"),
            ]
        )
    ]

    class Registry:
        def __init__(self, settings):
            self.rows = rows
            self.identity = digest(rows)

        def summary(self):
            return {"classes": 3}

    monkeypatch.setattr(planning, "Registry", Registry)
    result = planning.pilot_plan(cfg)
    runtime = json.loads((ROOT / result["config"]).read_text())
    episode = json.loads((ROOT / runtime["episode_manifest"]).read_text())
    assert episode["concepts"] == ["a", "b", "singleton"]
    assert set(episode["inventory_ids"]) == {row["inventory_id"] for row in rows}
    assert runtime["perception"]["ensemble_seeds"] == [2026]
    assert runtime["training"]["max_epochs"] == 3


def test_external_audit_cannot_write_frozen_earlier_artifacts(cfg):
    from meikural_v3.common import output
    from meikural_v3.external import audit_external

    path = output(cfg) / "audit.json"
    path.write_text(
        json.dumps(
            {
                "version": "new",
                "output_root": "AI_system/artifacts/historical",
                "retrieval_run_config": "AI_system/configs/historical.json",
            }
        )
    )
    with pytest.raises(ValueError, match="only under V3"):
        audit_external(path)


def test_development_refit_cannot_bypass_a_replacement_test(cfg):
    from meikural_v3.common import ROOT, output
    from meikural_v3.data import Registry

    overlay = json.loads((ROOT / cfg["role_overlay"]).read_text())
    overlay["scope"] = "fixed_epoch_source_refit"
    path = output(cfg) / "roles.json"
    path.write_text(json.dumps(overlay))
    cfg.update(
        fixed_epoch_refit=True,
        role_overlay=str(path),
        role_overlay_sha256=file_hash(path),
    )
    with pytest.raises(ValueError, match="replacement test audit"):
        Registry(cfg)


def test_llm_reads_existing_activity_evidence_without_inventing_refinement(cfg):
    from meikural_v3.reasoning import Tools
    from test_reasoning_server import FakeEngine

    engine = FakeEngine(cfg)
    result = engine.result
    eid = result["analysis_id"] + ":activity"
    result["evidence"].append(
        {
            "id": eid,
            "claim_type": "model_estimate",
            "measurement": "Automatic role estimate",
            "span": {"start_s": 0.0, "end_s": 1.0},
            "value": "lead_voice",
            "units": None,
            "source_id": result["analysis_id"],
            "release_id": result["release_id"],
            "quality": "automatic",
        }
    )
    result["segments"] = [
        {
            "span": {"start_s": 0.0, "end_s": 1.0},
            "axis": "role",
            "label": "lead_voice",
            "status": "automatic",
            "evidence_ids": [eid],
        }
    ]
    tools = Tools(engine, result)
    call = {
        "call_id": "activity",
        "tool": "inspect_interval",
        "arguments": {
            "analysis_id": result["analysis_id"],
            "start_s": 0.0,
            "end_s": 1.0,
            "measurement": "activity",
            "refine": False,
        },
    }
    response = tools.call(call)
    assert response["status"] == "ok" and response["evidence"][0]["id"] == eid
    call["arguments"]["refine"] = True
    assert tools.call(call)["status"] == "unavailable"


def test_lora_saves_only_adapters_and_updates_no_base_weights():
    from meikural_v3.adaptation import MERTLoRA

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].attn = nn.Module()
            self.layers[0].attn.query_proj = nn.Linear(1024, 1024)
            self.layers[0].attn.value_proj = nn.Linear(1024, 1024)

        def forward(self, input_values, output_hidden_states):
            x = input_values[..., None].expand(-1, -1, 1024)
            return SimpleNamespace(
                last_hidden_state=self.layers[0].attn.query_proj(x)
                + self.layers[0].attn.value_proj(x),
                feature_attention_mask=torch.ones(x.shape[:2], dtype=torch.bool),
            )

    base = Backbone()
    before = copy.deepcopy(base.state_dict())
    front = MERTLoRA({"last_layers": 1, "rank": 2, "alpha": 4, "dropout": 0.0}, base)
    item = {
        "waveform": torch.randn(1, 5),
        "acoustic": torch.zeros(1, 5, 1024),
        "valid": torch.ones(1, 5, dtype=torch.bool),
    }
    out = front(item)
    out.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() for p in front.parameters())
    assert all(p.grad is None for p in base.parameters())
    torch.optim.SGD(front.parameters(), lr=0.1).step()
    assert all(
        torch.equal(value, base.state_dict()[key]) for key, value in before.items()
    )
    assert all(key.startswith("adapters.") for key in front.state_dict())
    with pytest.raises(ValueError, match="waveform"):
        front({"acoustic": item["acoustic"]})
