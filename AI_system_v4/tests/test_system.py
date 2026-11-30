import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from meikural import acoustics
from meikural.common import config
from meikural.encoder import Encoder, pool
from meikural.orchestrator import Final, parse_action, verify_final
from meikural.training import groups, metrics, selected_chunks


def test_exact_cnn_masking_gradient_and_reload():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Encoder(64, 3, 0).eval()
    x = torch.randn(1, 1, 240, 1292)
    mask = torch.arange(1292)[None] < 216
    poisoned = x.clone()
    poisoned[:, :, :, 216:] = 999
    a, scores = model(x, mask)
    b, _ = model(poisoned, mask)
    assert a.shape == (1, 64) and scores.shape == (1, 3)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(a.norm(dim=1), torch.ones(1))
    scores.sum().backward()
    assert (
        model.projection.weight.grad is not None
        and torch.isfinite(model.projection.weight.grad).all()
    )
    fresh = Encoder(64, 3, 0).eval()
    fresh.load_state_dict(model.state_dict())
    torch.testing.assert_close(fresh(x, mask)[0], a)
    z = pool(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), [3.0, 1.0])
    torch.testing.assert_close(z, torch.tensor([3.0, 1.0]) / np.sqrt(10))


def test_group_labels_sampling_and_metrics():
    with pytest.raises(ValueError, match="Conflicting"):
        groups(
            [
                {"parent_group_id": "g", "label_id": label, "prepared_chunks": [{}]}
                for label in ["A", "B"]
            ]
        )
    chunks = list(range(21))
    sampled = selected_chunks(chunks, 8, np.random.default_rng(42))
    assert len(sampled) == len(set(sampled)) == 8
    report = metrics([0, 0, 1], [[9, 0], [0, 8], [0, 9]], ["A", "B"])
    assert report["top1"] == pytest.approx(2 / 3) and report["macro_recall"] == 0.75


def test_dtw_normalised_cost_and_missing_contour():
    distance = acoustics.dtw(np.ones(60) * 100, np.ones(60) * 107)
    assert distance["status"] == "ok" and distance["mean_absolute_cents_cost"] == 7
    assert (
        acoustics.dtw(
            np.r_[np.ones(30), np.full(20, np.nan), np.ones(30)], np.ones(80)
        )["status"]
        == "insufficient_evidence"
    )


def test_action_parser_and_numeric_citation_gate():
    with pytest.raises(ValueError):
        parse_action('{"type":"tool_call","name":"x","arguments":{},"extra":true}')
    value = Final(
        type="finalise",
        status="tentative",
        conclusion="Measured tonic is110 Hz.",
        evidence_ids=["E1"],
        limitations=["Experimental"],
    )
    assert verify_final(value, {"E1": {"hz": 110}})["numeric_claims_checked"]
    with pytest.raises(ValueError):
        verify_final(value, {})
    value.conclusion = "Measured tonic is999 Hz."
    with pytest.raises(ValueError):
        verify_final(value, {"E1": {"hz": 110}})

    value.conclusion = "90% sure"
    with pytest.raises(ValueError):
        verify_final(value, {"E1": {"hz": 110}})


def test_generation_stops_at_one_complete_json_action():
    from meikural.llm import json_object_end

    text = '{"type":"tool_call","arguments":{"text":"a } brace and \\" quote"}}\n{"type":"dispatch"}'
    end = json_object_end(text)
    assert json.loads(text[:end])["type"] == "tool_call"
    assert json_object_end('{"incomplete":{') is None


def test_gpu_inference_refuses_another_owner_and_shares_resident_vlm(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from meikural import common, llm
    from scripts.prepare_dataset import writer

    monkeypatch.setattr(common, "artifacts", lambda: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(llm, "_RESIDENT_MODEL", None)

    @common.gpu_inference
    def operation():
        return "called"

    with writer(tmp_path / ".gpu.lock"):
        with pytest.raises(RuntimeError, match="writer"):
            operation()
        monkeypatch.setattr(llm, "_RESIDENT_MODEL", SimpleNamespace(model=object()))
        assert operation() == "called"


def test_versioned_checkpoint_index_and_parent_exclusion(tmp_path, monkeypatch):
    import meikural.geometry as module
    from meikural.common import digest, file_hash, numerical_sources, save_json
    from meikural.preprocessing import atomic_npz
    from meikural.training import load_release, torch_save

    root = tmp_path / "models"
    folder = root / "D64"
    folder.mkdir(parents=True)
    model = Encoder(64, 2, 0).eval()
    torch_save(folder / "best.pt", {"model": model.state_dict()})
    state = {
        "protocol": "fixture",
        "header": {"identity": "fixture_dataset"},
        "rows": [],
        "by_id": {},
        "chunks": {},
        "folder": tmp_path / "features",
    }
    for pid, label, parent in [("A", "labelA", "pA"), ("B", "labelB", "pB")]:
        source = tmp_path / (pid + ".source")
        source.write_bytes(pid.encode())
        sha = file_hash(source)
        base = state["folder"] / "recordings" / pid
        base.mkdir(parents=True)
        chunk = {
            "chunk_id": "c" + pid,
            "start_seconds": 0.0,
            "end_seconds": 5.0,
            "overlap_weight_seconds": 5.0,
        }
        path = base / "chunk.npz"
        atomic_npz(
            path,
            stft=np.ones((240, 1292), np.float16) * (1 if pid == "A" else 0.5),
            valid_frames=np.arange(1292) < 216,
        )
        meta = {
            "identity": digest(["fixture", sha, [chunk]]),
            "files": {"chunk.npz": file_hash(path)},
            "chunks": [
                {
                    "chunk_id": "c" + pid,
                    "path": "chunk.npz",
                    "sha256": file_hash(path),
                    "status": "ready",
                }
            ],
        }
        save_json(base / "receipt.json", meta)
        save_json(
            base / "COMPLETE.json", {"receipt_sha256": file_hash(base / "receipt.json")}
        )
        row = {
            "performance_id": pid,
            "label_id": label,
            "label_name": label,
            "role": "fit",
            "source_path": str(source),
            "audio_sha256": sha,
            "parent_group_id": parent,
            "artist_ids": [],
            "eligible_for_reference_index": True,
        }
        state["rows"].append(row)
        state["by_id"][pid] = row
        state["chunks"][pid] = [chunk]
    run = {
        "scope": "full_development",
        "protocol": "fixture",
        "dataset": "fixture_dataset",
        "dimension": 64,
        "labels": ["labelA", "labelB"],
        "encoder_settings": {"dropout": 0},
        "sources": numerical_sources(),
        "torch_version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
    }
    save_json(folder / "run.json", run)
    save_json(folder / "metrics.json", {})
    save_json(
        folder / "COMPLETE.json",
        {
            "checkpoint_sha256": file_hash(folder / "best.pt"),
            "run_sha256": file_hash(folder / "run.json"),
            "metrics_sha256": file_hash(folder / "metrics.json"),
        },
    )
    monkeypatch.setattr(module, "models_root", lambda: root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    report = module.index_release(state, 64)
    assert report["rows"] == 2 and report["chunks"] == 2

    class TestRegistry:
        def __init__(self):
            self.state = state
            self.chunk_map = state["chunks"]

        def row(self, pid):
            return state["by_id"][pid]

        def receipt(self, pid):
            base = state["folder"] / "recordings" / pid
            return json.loads((base / "receipt.json").read_text()), base

    registry = TestRegistry()
    geo = module.Geometry(registry)
    result = geo.nearest("A", "D64", 10)
    assert [r["performance_id"] for r in result["neighbours"]] == ["B"]
    state["protocol"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        load_release(folder, state)


def test_text_ingestion_uses_verified_line_citations(tmp_path, monkeypatch):
    import meikural.knowledge as module

    monkeypatch.setattr(module, "ROOT", tmp_path)
    books = module.Knowledge()
    source = tmp_path / "book.txt"
    source.write_text(
        "A supplied text\nYaman and Sa are terms in this example.\nNo PDF pages are present.\n"
    )
    result = books.ingest_text(source, "Fixture book", "text_test")
    assert result["rules_created"] == 0
    assert (
        books.ingest_text(source, "Fixture book", "text_test")["status"]
        == "already_registered"
    )
    passage = books.search("Yaman", 1)["passages"][0]
    assert passage["citation"] == {"kind": "lines", "start": 1, "end": 3}
    doc = books.page(passage["document_id"])
    assert doc["page_number"] is None and "image_file" not in doc


@pytest.fixture(scope="module")
def tools():
    from meikural.registry import Registry
    from meikural.tools import Tools

    return Tools(Registry())


def test_all_p0_schemas_and_query_truth_hiding(tools):
    assert len(tools.catalogue) == 70
    pid = "hf-2c27fa7321d20f2802883193"
    tools.query_pid = pid
    result = tools.call("get_performance", {"pid": pid})["measurements"]
    assert "label_id" not in result and "source_path" not in result
    chunks = tools.call("get_chunks", {"pid": pid})["measurements"]["chunks"]
    assert all("label_id" not in c for c in chunks)
    with pytest.raises(ValueError):
        tools.call("audio_info", {"pid": pid, "filename": "/etc/passwd"})
    with pytest.raises(ValueError):
        tools.call("audio_info", {"pid": pid}, "knowledge")
    with pytest.raises(ValueError):
        tools.call("os.system", {"cmd": "true"})
    with pytest.raises(ValueError):
        tools.call("audio_info", {"pid": "../../etc/passwd"})


def test_actual_cached_acoustic_tools_and_source_search(tools):
    pid = "hf-2c27fa7321d20f2802883193"
    assert (
        tools.call("get_global_tonic", {"pid": pid})["measurements"][
            "provided_tonic_used"
        ]
        is False
    )
    for name in [
        "waveform",
        "spectrogram",
        "pitch_contour",
        "swara_sequence",
        "pitch_histogram",
        "register_distribution",
        "note_transitions",
        "melodic_direction",
        "lead_melody_quality",
        "phrase_candidates",
    ]:
        result = tools.call(name, {"pid": pid, "start": 0.0, "end": 5.0})
        assert result["status"] == "ok", (name, result)
    assert tools.call("search_corpus", {"query": "Sa", "k": 1})["measurements"][
        "passages"
    ]
    assert (
        tools.call("get_raag_rules", {"raag": "not_a_rule"})["status"] == "unavailable"
    )


class FixtureModel:
    """Only a transaction fixture; production/runtime verification uses actual Qwen."""

    def __init__(self):
        self.responses = iter(
            [
                {
                    "type": "dispatch",
                    "agent": "acoustic",
                    "objective": "Get duration",
                    "arguments": {},
                },
                {
                    "type": "tool_call",
                    "name": "audio_info",
                    "arguments": {"pid": "hf-2c27fa7321d20f2802883193"},
                },
                {
                    "type": "specialist_result",
                    "observations": [
                        {"statement": "Duration measured", "evidence_ids": ["E0001"]}
                    ],
                },
                {
                    "type": "finalise",
                    "status": "insufficient_evidence",
                    "conclusion": "Acoustic duration alone does not identify a raag.",
                    "evidence_ids": ["E0001"],
                    "limitations": ["Fixture mechanics only"],
                },
            ]
        )

    def reply(self, *args, **kwargs):
        return json.dumps(next(self.responses))


def test_ledger_dispatch_and_real_tool_roundtrip_fixture(tools):
    from meikural.orchestrator import Orchestrator

    result = Orchestrator(tools, FixtureModel()).run(
        "hf-2c27fa7321d20f2802883193", "Fixture dispatch only"
    )
    assert (
        result["state"] == "complete"
        and result["dispatch_count"] == 1
        and result["tool_calls"] == 1
    )
    assert (
        result["evidence"]["E0001"]["result"]["measurements"]["duration_seconds"] == 20
    )
    assert result["verification"]["musical_truth_verified"] is False


def test_knowledge_cannot_cite_only_acoustic_evidence(tools):
    from meikural.orchestrator import Orchestrator

    model = FixtureModel()
    base = list(model.responses)[:3]
    model.responses = iter(
        base
        + [
            {
                "type": "dispatch",
                "agent": "knowledge",
                "objective": "Find a definition",
                "arguments": {},
            }
        ]
        + [
            {
                "type": "specialist_result",
                "observations": [
                    {"statement": "Unsupported definition", "evidence_ids": ["E0001"]}
                ],
            }
        ]
        * (config()["investigation"]["json_retries"] + 1)
    )
    result = Orchestrator(tools, model).run(
        "hf-2c27fa7321d20f2802883193", "Cross-role citation refusal fixture"
    )
    assert result["state"] == "unavailable_or_budget_exhausted"
    assert any(
        "actual knowledge tool" in t.get("validation_error", "")
        for t in result["trace"]
    )


def test_array_artifacts_are_immutable(tmp_path, monkeypatch):
    import meikural.tools as module

    monkeypatch.setattr(module, "artifacts", lambda: tmp_path)
    instance = module.Tools.__new__(module.Tools)
    instance.artifact_map = {}
    value = np.arange(7, dtype=np.float32) + 0.314159
    first = instance.compact(value)
    second = instance.compact(value)
    assert first["artifact_id"] == second["artifact_id"]
    info = instance.artifact_info(first["artifact_id"])
    Path(info["path"]).write_bytes(b"corruption")
    with pytest.raises(ValueError, match="changed"):
        instance.artifact_info(first["artifact_id"])


def test_reencoded_query_is_screened_without_learning(tmp_path, monkeypatch, tools):
    import subprocess

    import meikural.registry as module

    row = tools.registry.row("hf-2c27fa7321d20f2802883193")
    target = tmp_path / "reencoded.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            row["source_path"],
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        check=True,
    )
    registry = module.Registry.__new__(module.Registry)
    registry.state = {"rows": [row]}
    monkeypatch.setattr(module, "artifacts", lambda: tmp_path)
    screen = registry.screen_duplicates(target, "query-fixture")
    assert row["parent_group_id"] in screen["duplicate_parent_groups"]


def test_reference_diversity_does_not_count_the_query(tools, monkeypatch):
    pid = "hf-2c27fa7321d20f2802883193"
    query = tools.registry.row(pid)
    reference = next(
        r
        for r in tools.registry.state["rows"]
        if r["role"] == "fit" and r["parent_group_id"] != query["parent_group_id"]
    )
    monkeypatch.setattr(tools, "query_pid", pid)
    monkeypatch.setattr(
        tools,
        "evidence",
        {
            "E1": {"performance_id": pid, "parent_group_id": query["parent_group_id"]},
            "E2": {
                "performance_id": reference["performance_id"],
                "parent_group_id": reference["parent_group_id"],
            },
        },
    )
    result = tools.call("reference_diversity", {"evidence_ids": ["E1", "E2"]})
    assert result["measurements"]["distinct_parents"] == 1


def test_local_http_csrf_playback_jobs_and_artifact_tamper(tools):
    from meikural.studio import create_app

    app = create_app(tools.registry, model=object())
    client = app.test_client()
    token = app.extensions["v4"]["token"]
    pid = "hf-2c27fa7321d20f2802883193"
    assert client.get("/").status_code == 200
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/tool", json={}).status_code == 403
    response = client.post(
        "/api/tool",
        json={"name": "audio_info", "arguments": {"pid": pid}},
        headers={"X-V4-Token": token},
    )
    assert response.status_code == 202
    for _ in range(100):
        job = client.get("/api/jobs/" + response.json["job_id"]).json
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.01)
    assert job["state"] == "complete"
    assert (
        client.get("/audio/" + pid, headers={"Range": "bytes=0-31"}).status_code == 206
    )
    assert client.get("/artifact/../../etc/passwd").status_code == 404
    app.extensions["v4"]["executor"].shutdown(wait=True)
