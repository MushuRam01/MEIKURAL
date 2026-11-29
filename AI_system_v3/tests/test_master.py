import copy
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from meikural_v3.common import ROOT, file_hash, output, save_json, save_npz
from meikural_v3.evaluation import ensemble_scores
from meikural_v3.geometry import Geometry, load_geometry, neighbours, project
from meikural_v3.local_llm import create_llm_app, parse_reply
from meikural_v3.model import Hierarchy
from meikural_v3.reasoning import Tools
from meikural_v3.training import class_weights


def test_balanced_loss_has_unit_expected_weight():
    frequencies = {"a": 1, "b": 9}
    weights = class_weights(["a", "b"], frequencies, "cpu", True)
    assert float((weights * torch.tensor([1, 9])).sum() / 10) == pytest.approx(1)
    assert float(weights[0] / weights[1]) == pytest.approx(9)


def test_balanced_fusion_preserves_input_variation(cfg, item):
    torch.manual_seed(2026)
    model = Hierarchy(cfg["perception"], 2).eval()
    assert model.modality_embeddings.weight.norm(dim=-1).max() < 1
    other = copy.deepcopy(item)
    other["acoustic"] = torch.randn_like(other["acoustic"])
    with torch.inference_mode():
        a, b = model([item])["embedding"], model([other])["embedding"]
    assert torch.isfinite(a).all() and float((a - b).norm()) > 0.01


def test_geometric_space_uses_one_seed_not_average(monkeypatch):
    from meikural_v3 import evaluation

    def score(model, *args):
        return [
            {"group": "one", "truth": "a", "logits": model[0], "embedding": model[1]}
        ]

    monkeypatch.setattr(evaluation, "score", score)
    rows = ensemble_scores([([3, 1], [1, 0]), ([1, 3], [-1, 0])], None, {})
    assert rows[0]["embedding"] == [1, 0] and rows[0]["logits"] == [2, 2]


def test_neighbours_exclude_same_source_and_parent():
    rows = [
        {"checksum": c, "group": g}
        for c, g in [
            ("query", "one"),
            ("other", "query-parent"),
            ("different", "three"),
        ]
    ]
    result = neighbours(
        [1, 0],
        np.array([[1, 0], [1, 0], [0, 1]]),
        rows,
        {"file_checksum": "query", "evidence_group": "query-parent"},
        3,
    )
    assert len(result) == 1 and result[0]["angle_degrees"] == pytest.approx(90)


def test_projection_and_memory_integrity(cfg):
    a, q, variance = project([[1, 0], [0, 1], [-1, 0]], [[0.5, 0.5]])
    assert a.shape == (3, 2) and q.shape == (1, 2) and variance == pytest.approx(1)
    with pytest.raises(ValueError):
        project([[1, 0]], [[0, 1]], [0, 0])
    folder = output(cfg) / "models/geometry"
    save_npz(folder / "vectors.npz", vectors=np.array([[1, 0]], np.float32))
    save_json(
        folder / "index.json",
        {
            "release": "one",
            "rows": [{"role": "fit"}],
            "payload_sha256": file_hash(folder / "vectors.npz"),
        },
    )
    assert len(load_geometry(cfg, "one")[1]) == 1
    with pytest.raises(ValueError):
        load_geometry(cfg, "different")
    (folder / "vectors.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        load_geometry(cfg, "one")


def test_geometry_tool_schema_and_evidence(cfg, monkeypatch):
    analysis = json.loads(
        (ROOT / "AI_system_v3/examples/analysis.synthetic.json").read_text()
    )
    engine = SimpleNamespace(cfg=cfg)
    monkeypatch.setattr(Geometry, "__init__", lambda self, *args: None)
    monkeypatch.setattr(
        Geometry,
        "inspect",
        lambda self, args: {
            "kind": "trajectory",
            "passages": [
                {
                    "start_s": 0,
                    "end_s": 30,
                    "neighbours": [{"asset_id": "ref", "label": "Yaman"}],
                }
            ],
        },
    )
    tools = Tools(engine, analysis)
    request = {
        "call_id": "geometry",
        "tool": "inspect_geometry",
        "arguments": {
            "analysis_id": analysis["analysis_id"],
            "start_s": 0,
            "end_s": 30,
            "limit": 3,
            "view": "trajectory",
        },
    }
    result = tools.call(request)
    assert result["evidence"][0]["value"] == "Yaman"
    assert result["evidence"][0]["id"] in tools.allowed_evidence
    request["arguments"]["view"] = "dimensions"
    with pytest.raises(Exception, match="dimensions"):
        tools.call(request)


def test_qwen_tools_are_parsed_without_execution(cfg):
    reply = '<tool_call>{"name":"get_decision","arguments":{"analysis_id":"one"}}</tool_call>'
    assert (
        parse_reply(reply, {"get_decision"})["tool_calls"][0]["function"]["name"]
        == "get_decision"
    )
    assert parse_reply(reply.removeprefix("<tool_call>"), {"get_decision"})[
        "tool_calls"
    ]
    with pytest.raises(ValueError):
        parse_reply(reply, {"other"})
    app = create_llm_app(cfg, generator=lambda body: {"choices": [], "usage": {}})
    client = app.test_client()
    assert client.get("/health").json["revision"] == cfg["llm"]["revision"]
    assert client.get("/health", headers={"Host": "remote.example"}).status_code == 403
    assert (
        client.post(
            "/v1/chat/completions", json={"model": "wrong", "messages": []}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": cfg["llm"]["model_id"], "messages": []},
        ).status_code
        == 200
    )


def test_cleanup_only_targets_disposable_directories(tmp_path):
    path = ROOT / "AI_system_v3/scripts/clean_runs.py"
    spec = importlib.util.spec_from_file_location("clean_runs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in (
        "features_v2",
        "llm_weights",
        "raag_v3_003",
        "smoke_old",
        "raag_v3_002_pilot",
    ):
        (tmp_path / name).mkdir()
    assert {r["name"] for r in module.plan(tmp_path)} == {
        "smoke_old",
        "raag_v3_002_pilot",
    }
    (tmp_path / "smoke_link").symlink_to(
        tmp_path / "features_v2", target_is_directory=True
    )
    with pytest.raises(ValueError, match="real"):
        module.plan(tmp_path)


def test_llm_snapshot_preparation_is_repeatable_and_checks_integrity(
    cfg, tmp_path, monkeypatch
):
    import huggingface_hub
    from meikural_v3 import local_llm

    monkeypatch.setattr(local_llm, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *args, **kwargs: str(tmp_path)
    )
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert local_llm.prepare_llm(cfg) == local_llm.prepare_llm(cfg)
    assert local_llm.verify_model(cfg)
    (tmp_path / "model.safetensors").write_bytes(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        local_llm.verify_model(cfg)
