"""Coverage is computed from actual tool results, not model task descriptions."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from meikural.common import config, file_hash
from meikural.coverage import collect_coverage, coverage_intervals
from meikural.orchestrator import Orchestrator
from meikural.tools import Tools, catalogue


def test_overlap_union_retains_gaps_without_double_counting():
    assert coverage_intervals([[0, 30], [15, 45], [60, 90]], 100) == {
        "covered_seconds": 75.0,
        "gaps": [[45, 60], [90, 100]],
    }


class FixtureTools:
    def __init__(self, missing=False):
        self.registry = SimpleNamespace(
            row=lambda pid: {"duration_seconds": 100.0},
            chunk_map={"Q": [1, 2, 3, 4]},
        )
        self.catalogue = catalogue()
        self.calls = []
        self.missing = missing

    def schemas(self, role):
        return []

    def call(self, name, arguments, role):
        self.calls.append((role, name, arguments))
        value = {}
        if name == "trajectory":
            assert arguments["all_chunks"] is True
            value = {
                "sampled_chunks": 3 if self.missing else 4,
                "intervals": [[0, 30], [25, 55], [75, 100]]
                if self.missing
                else [[0, 30], [25, 55], [50, 80], [75, 100]],
            }
        elif name == "pitch_contour":
            value = {"voiced_proxy_fraction": 0.7, "pitch_median_hz": 155.0}
        elif self.missing and name == "spectrogram":
            return {"status": "unavailable", "reason": "Fixture missing tonic"}
        return {"status": "ok", "measurements": value}

    def master(self, name, **args):
        assert name == "check_evidence"
        return {"valid": True}


class FinalModel:
    def __init__(self):
        self.context = None

    def reply(self, system, context, images):
        self.context = context
        return json.dumps(
            {
                "type": "finalise",
                "status": "insufficient_evidence",
                "conclusion": "Identity remains uncertain.",
                "evidence_ids": [],
                "limitations": ["Synthetic evidence only"],
            }
        )


@pytest.mark.parametrize("enabled", [False, True])
def test_forced_evidence_precedes_model_and_off_means_no_forced_calls(
    tmp_path, monkeypatch, enabled
):
    from meikural import orchestrator

    monkeypatch.setattr(orchestrator, "artifacts", lambda: tmp_path)
    # Even after the old deadline, unlimited mode reaches the model.
    ticks = iter(range(0, 100000, 1000))
    monkeypatch.setattr(orchestrator.time, "monotonic", lambda: next(ticks))
    tools, model = FixtureTools(), FinalModel()
    result = Orchestrator(tools, model).run(
        "Q", "Inspect the recording", "muq", full_coverage=enabled
    )
    assert result["state"] == "complete"
    assert result["full_coverage"] is enabled
    assert model.context["remaining_wall_seconds"] is None
    if enabled:
        assert len(tools.calls) == 11
        assert result["coverage"]["status"] == "complete"
        assert result["coverage"]["embedding_scan"]["covered_seconds"] == 100
        assert result["coverage"]["detailed_acoustics"]["covered_seconds"] == 90
        assert model.context["coverage"]["scan_evidence_id"] == "E0002"
        assert [
            p["interval_seconds"] for p in result["coverage"]["acoustic_passages"]
        ] == [[0, 30], [35, 65], [70, 100]]
        assert all(e["arguments"]["pid"] == "Q" for e in result["evidence"].values())
    else:
        assert not tools.calls and "coverage" not in result


def test_failed_windows_and_acoustics_cannot_claim_complete():
    tools = FixtureTools(missing=True)
    records = []

    def record(role, name, arguments):
        result = tools.call(name, arguments, role)
        entry = {"evidence_id": f"E{len(records)}", "result": result, "tool": name}
        records.append(entry)
        return entry

    value = collect_coverage(tools.registry, "Q", "muq", record)
    assert value["status"] == "partial"
    assert value["embedding_scan"]["gaps"] == [[55, 75]]
    assert value["detailed_acoustics"]["covered_seconds"] == 0
    assert all(
        "spectrogram" not in p["successful_tools"] for p in value["acoustic_passages"]
    )


def test_full_trajectory_ignores_sampling_cap_and_records_skips(tmp_path):
    path = tmp_path / "reference"
    path.write_text("fixture")
    chunks = [
        {"chunk_id": f"c{i}", "start_seconds": i * 10.0, "end_seconds": (i + 1) * 10.0}
        for i in range(205)
    ]
    rows = {
        "Q": {"parent_group_id": "Q", "audio_sha256": "query"},
        "R": {
            "parent_group_id": "R",
            "audio_sha256": file_hash(path),
            "source_path": str(path),
            "label_id": "L",
            "label_name": "Label",
        },
    }
    attempted = []

    def encode(pid, space, start, end):
        attempted.append(start)
        if start == 1000:
            raise ValueError("Fixture corrupt window")
        return np.array([1.0, 0.0]), np.array([True])

    tool = Tools.__new__(Tools)
    tool.registry = SimpleNamespace(chunk_map={"Q": chunks}, row=lambda pid: rows[pid])
    tool.geo = SimpleNamespace(
        encode=encode,
        memory=lambda space: (
            {"choice": "D64"},
            {
                "chunk_vectors": np.array([[1.0, 0.0]]),
                "chunk_ids": ["r"],
                "chunk_performance_ids": ["R"],
            },
            {},
        ),
    )
    value = tool.geometry("trajectory", pid="Q", space="D64", all_chunks=True)
    assert attempted == list(np.arange(205) * 10)
    assert value["sampled_chunks"] == 204 and value["total_chunks"] == 205
    assert value["skipped_chunks"] == [
        {"chunk_id": "c100", "reason": "Fixture corrupt window"}
    ]
    assert value["all_chunks_requested"] is True
    attempted.clear()
    tool.geometry("trajectory", pid="Q", space="D64")
    assert len(attempted) == config()["tools"]["trajectory_max_chunks"]


def test_full_coverage_api_validates_boolean_and_passes_toggle(monkeypatch):
    import time

    from meikural.studio import create_app

    seen = []
    monkeypatch.setattr(
        Orchestrator,
        "run",
        lambda self, *args, **kwargs: seen.append(kwargs) or {"state": "complete"},
    )
    app = create_app(model=FinalModel())
    client = app.test_client()
    headers = {"X-V4-Token": app.extensions["v4"]["token"]}
    body = {
        "pid": "hf-2c27fa7321d20f2802883193",
        "question": "Inspect",
        "space": "muq",
        "full_coverage": "true",
    }
    try:
        assert (
            client.post("/api/investigate", json=body, headers=headers).status_code
            == 400
        )
        body["full_coverage"] = True
        response = client.post("/api/investigate", json=body, headers=headers)
        assert response.status_code == 202
        for _ in range(100):
            job = client.get("/api/jobs/" + response.json["job_id"]).json
            if job["state"] not in ("queued", "running"):
                break
            time.sleep(0.01)
        assert job["state"] == "complete" and seen[0]["full_coverage"] is True
    finally:
        app.extensions["v4"]["executor"].shutdown(wait=True)


def test_explicit_old_deadline_still_stops(monkeypatch, tmp_path):
    from meikural import orchestrator

    cfg = copy.deepcopy(config())
    cfg["investigation"]["wall_seconds"] = 0
    monkeypatch.setattr(orchestrator, "config", lambda: cfg)
    monkeypatch.setattr(orchestrator, "artifacts", lambda: tmp_path)
    model = FinalModel()
    result = Orchestrator(FixtureTools(), model).run("Q", "Inspect")
    assert (
        result["state"] == "unavailable_or_budget_exhausted" and model.context is None
    )


def test_short_recording_deduplicates_passages():
    tools = FixtureTools()
    tools.registry.row = lambda pid: {"duration_seconds": 10.0}
    records = []

    def record(role, name, arguments):
        records.append((name, arguments))
        return {
            "evidence_id": f"E{len(records)}",
            "tool": name,
            "result": tools.call(name, arguments, role),
        }

    value = collect_coverage(tools.registry, "Q", "muq", record)
    assert len(value["acoustic_passages"]) == 1
    assert value["acoustic_passages"][0]["interval_seconds"] == [0, 10]
    assert next(a for n, a in records if n == "spectrogram")["relative"] is False


def test_all_chunks_schema_is_optional_strict_boolean():
    model = catalogue()["trajectory"]["model"]
    assert model.model_validate({"pid": "Q", "space": "muq"}).all_chunks is False
    with pytest.raises(ValueError):
        model.model_validate({"pid": "Q", "space": "muq", "all_chunks": "true"})


def test_initial_knowledge_reuses_refs_and_searches_without_invented_notes():
    from meikural.coverage import collect_initial_knowledge

    refs = {
        "tool": "nearest_performances",
        "arguments": {"pid": "Q", "space": "muq"},
        "result": {
            "measurements": {
                "neighbours": [
                    {"label_name": "Bhairav", "label_id": "r1"},
                    {"label_name": "Todi", "label_id": "r2"},
                ]
            }
        },
    }
    calls = []

    def record(role, name, args):
        calls.append((role, name, args))
        return {"evidence_id": f"E{len(calls)}", "result": {"status": "unavailable"}}

    result = collect_initial_knowledge({"E0": refs}, "Q", "muq", record)
    assert len(calls) == 17 and all(c[0] == "knowledge" for c in calls)
    assert result["candidates"] == ["Bhairav", "Todi"]
    assert sum(c[1] == "search_corpus" for c in calls) == 2
    assert not any(c[1] in ("find_raags_by_swaras", "get_taal_rules") for c in calls)
    assert len(result["evidence_ids"]) == 17
    assert next(c[2] for c in calls if c[1] == "compare_raag_rules") == {
        "raags": ["r1", "r2"]
    }


def test_initial_knowledge_uses_real_passage_alternatives():
    from meikural.coverage import collect_initial_knowledge

    evidence = {
        "E1": {
            "tool": "nearest_performances",
            "arguments": {"pid": "Q", "space": "muq"},
            "result": {
                "measurements": {"neighbours": [{"label_name": "A", "label_id": "a"}]}
            },
        },
        "E2": {
            "tool": "trajectory",
            "arguments": {"pid": "Q", "space": "muq"},
            "result": {
                "measurements": {
                    "support": [
                        {"reference_candidates": [{"label_name": "B", "label_id": "b"}]}
                    ]
                }
            },
        },
    }
    calls = []

    def record(role, name, args):
        calls.append(name)
        return {"evidence_id": str(len(calls))}

    result = collect_initial_knowledge(evidence, "Q", "muq", record)
    assert result["candidates"] == ["A", "B"] and len(calls) == 17
    assert len(evidence["E1"]["result"]["measurements"]["neighbours"]) == 1
