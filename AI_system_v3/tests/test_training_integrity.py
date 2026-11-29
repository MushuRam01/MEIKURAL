import copy
import json
from pathlib import Path

import pytest
import torch
from meikural_v3.common import digest, file_hash, output, save_json
from meikural_v3.model import Hierarchy


def test_real_numeric_fit_reload_and_eval(cfg, item, monkeypatch):
    from meikural_v3 import evaluation, training

    cfg["training"] = copy.deepcopy(cfg["training"])
    cfg["training"]["loss_weights"]["supervised_contrastive"] = 0
    cfg["perception"] = dict(
        cfg["perception"], d_model=24, ffn_dim=96, local_layers=1, performance_layers=1
    )
    rows = [
        {
            "inventory_id": f"{role}-{label}-{i}",
            "file_checksum": f"{role}-{label}-{i}",
            "evidence_group": f"{role}-{label}-{i}",
            "label_id": label,
            "label": label,
            "role": role,
        }
        for role in ("fit", "selection")
        for label in ("a", "b")
        for i in range(1)
    ]

    class Registry:
        def __init__(self, cfg):
            self.rows = rows
            self.by_id = {r["inventory_id"]: r for r in rows}
            self.names = {"a": "A", "b": "B"}
            self.identity = digest(rows)

    class Features:
        def __init__(self, cfg, registry):
            self.protocol = "fixture"

        def receipt_path(self, checksum):
            return checksum

        def load(self, receipt, device, limit=None):
            selected = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in item.items()
            }
            return [selected], {}

    monkeypatch.setattr(training, "Registry", Registry)
    monkeypatch.setattr(training, "Features", Features)
    monkeypatch.setattr(evaluation, "Registry", Registry)
    monkeypatch.setattr(evaluation, "Features", Features)
    release = training.fit(cfg, selected=rows, epochs=1, seeds=[2026])
    assert len(release["fit_groups"]) == len(release["selection_groups"]) == 2
    models, reloaded = training.load(cfg)
    with torch.no_grad():
        assert torch.isfinite(models[0]([item])["logits"]).all()
    report = evaluation.evaluate(cfg, selected=rows)
    assert report["known_groups"] == 2 and not report["failures"]
    assert report["accepted_identities"] == 0
    candidate = output(cfg) / "distillation_fixture"
    trained = training.fit(
        cfg,
        selected=rows,
        target=candidate,
        epochs=1,
        seeds=[2027],
        teacher={"config": cfg, "path": str(output(cfg) / "models")},
    )
    assert trained["models"][0]["parameters"] == release["models"][0]["parameters"]
    source = output(cfg) / "new_concept.fixture"
    source.write_bytes(b"reviewed fixture, not real feedback")
    extra = dict(
        rows[0],
        inventory_id="new",
        feedback_id="reviewed",
        source_path=str(source),
        file_checksum=file_hash(source),
        evidence_group="new-parent",
        label_id="c",
        label="C",
        role="fit",
    )
    extended = training.fit(
        dict(cfg, warm_start_release={"path": "unused-old-class-map"}),
        selected=rows,
        target=output(cfg) / "expanded_fixture",
        epochs=1,
        seeds=[2026],
        extra=[extra],
        teacher={"config": cfg, "path": str(output(cfg) / "models")},
    )
    assert extended["labels"] == ["a", "b", "c"] and extended["learning_ids"] == [
        "reviewed"
    ]
    refit_cfg = dict(cfg, fixed_epoch_refit=True)
    refit = training.fit(
        refit_cfg,
        selected=[r for r in rows if r["role"] == "fit"],
        target=output(cfg) / "fixed_refit",
        epochs=2,
        seeds=[2026],
    )
    assert refit["selection_groups"] == []
    assert refit["models"][0]["selection"]["accuracy"] is None
    weights = Path(reloaded["models"][0]["weights"])
    weights.write_bytes(weights.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        training.load(cfg)


def test_episode_role_reclassification_refused(cfg, monkeypatch):
    from meikural_v3 import training

    row = {"inventory_id": "protected", "file_checksum": "sha", "role": "selection"}

    class Registry:
        def __init__(self, cfg):
            self.by_id = {"protected": row}

    monkeypatch.setattr(training, "Registry", Registry)
    with pytest.raises(ValueError, match="illegally reclassified"):
        training.fit(cfg, selected=[dict(row, role="fit")])


def test_partial_preparation_never_fits(cfg, monkeypatch):
    from meikural_v3 import data

    class Registry:
        def __init__(self, cfg):
            self.identity = "fixture"
            self.rows = []

        def assert_external_stable(self):
            return None

    monkeypatch.setattr(data, "Registry", Registry)
    save_json(
        output(cfg) / "preparation.json",
        {"identity": "fixture", "complete": True, "limited": True, "failures": []},
    )
    with pytest.raises(ValueError, match="Full preparation"):
        data.prepared(cfg)


def test_task_annotations_need_provenance_and_cannot_fit_selection_as_train(
    cfg, tmp_path
):
    from types import SimpleNamespace

    from meikural_v3.annotations import load_annotations

    row = {
        "inventory_id": "one",
        "kind": "section",
        "label": "alap",
        "start_s": 0,
        "end_s": 1,
        "reviewed": False,
        "reviewer": "reviewer",
        "reference_type": "automatic",
    }
    registry = SimpleNamespace(identity="fixture", by_id={"one": {"role": "fit"}})
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps({"registry_identity": "fixture", "entries": [row]}))
    cfg.update(
        reviewed_annotations=str(path), reviewed_annotations_sha256=file_hash(path)
    )
    with pytest.raises(ValueError, match="Independent human"):
        load_annotations(cfg, registry)


def test_padding_cannot_change_real_states(cfg, item):
    model = Hierarchy(cfg["perception"], 2).eval()
    n = item["acoustic"].shape[1]
    padded = copy.deepcopy(item)
    for key, rate in (("acoustic", 1), ("melody", 4), ("rhythm", 4)):
        padded[key] = torch.cat([item[key], torch.randn_like(item[key])], 1)
    padded["valid"] = torch.cat([item["valid"], torch.zeros_like(item["valid"])], 1)
    padded["position"] = (torch.arange(n * 2)[None] + 0.5) / 25
    with torch.no_grad():
        a = model.window(item)
        b = model.window(padded)[:, :n]
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_training_lock_precedes_metadata_mutations(cfg):
    from meikural_v3.common import writer
    from meikural_v3.training import fit

    base = output(cfg) / "models"
    with writer(base / ".fit.lock"), pytest.raises(RuntimeError, match="writer"):
        fit(cfg)
    assert not (base / "run.json").exists()
