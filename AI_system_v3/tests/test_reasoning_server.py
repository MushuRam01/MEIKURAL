import copy
import io
import json
import time
from types import SimpleNamespace

import pytest
from jsonschema import ValidationError
from meikural_v3.common import ROOT, output
from meikural_v3.learning import Ledger
from meikural_v3.reasoning import Tools, explain, verify_answer
from meikural_v3.server import create_app


class FakeEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = output(cfg) / "models"
        self.release = None
        self.registry = SimpleNamespace(
            labels=["a"], names={"a": "Example A"}, by_id={}
        )
        self.catalog = SimpleNamespace(
            records={"held": {"final_label": {"name_canonical": "Charukeshi"}}}
        )
        self.result = json.loads(
            (ROOT / "AI_system_v3/examples/analysis.synthetic.json").read_text()
        )
        self.result.update(analysis_id="a" * 24)
        self.path = output(cfg) / "test.wav"
        self.path.write_bytes(b"fixture")

    def state(self):
        return {"model_ready": False, "version": "fixture", "classes": 1}

    def saved(self, identifier, private=False):
        if identifier != self.result["analysis_id"]:
            raise ValueError("Unknown analysis")
        return (
            {"path": str(self.path), "receipt": str(self.path)}
            if private
            else self.result
        )

    def origin(self, path):
        return {"protected": self.result["protected"]}

    def analyse(self, path, progress):
        return self.result


def test_tools_forbid_writes_and_other_analysis(cfg):
    engine = FakeEngine(cfg)
    tools = Tools(engine, engine.result)
    with pytest.raises(ValidationError):
        tools.call({"call_id": "one", "tool": "train", "arguments": {}})
    with pytest.raises(PermissionError):
        tools.call(
            {
                "call_id": "one",
                "tool": "get_analysis_summary",
                "arguments": {"analysis_id": "other"},
            }
        )
    result = tools.call(
        {
            "call_id": "one",
            "tool": "get_decision",
            "arguments": {"analysis_id": engine.result["analysis_id"]},
        }
    )
    assert result["data"]["decision"]["accepted_identity"] is None


def test_llm_hallucination_and_acceptance_refused(cfg):
    engine = FakeEngine(cfg)
    result = engine.result
    with pytest.raises(ValueError):
        verify_answer(
            {
                "summary": "certain",
                "claims": [],
                "decision": {"state": "supported_known"},
            },
            result,
            {},
        )
    with pytest.raises(ValueError):
        verify_answer(
            {
                "summary": "test",
                "claims": [{"text": "invented", "evidence_ids": ["absent"]}],
                "decision": result["decision"],
            },
            result,
            {},
        )


def test_actual_llm_protocol_two_turns(cfg):
    engine = FakeEngine(cfg)
    counter = []

    def transport(body):
        counter.append(copy.deepcopy(body))
        if len(counter) == 1:
            return {
                "usage": {"completion_tokens": 20},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_decision",
                                        "arguments": json.dumps(
                                            {
                                                "analysis_id": engine.result[
                                                    "analysis_id"
                                                ]
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
            }
        return {
            "usage": {"completion_tokens": 20},
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "summary": "Identity remains unvalidated.",
                                "claims": [],
                                "decision": engine.result["decision"],
                            }
                        ),
                    }
                }
            ],
        }

    result = explain(engine, engine.result, "What is supported?", True, transport)
    assert result["mode"] == "local_llm"
    assert len(result["trace"]) == 1
    assert counter[1]["messages"][-1]["role"] == "tool"


def test_unavailable_llm_falls_back(cfg):
    engine = FakeEngine(cfg)

    def fail(body):
        raise OSError("service unavailable")

    result = explain(engine, engine.result, "Explain", True, fail)
    assert result["mode"] == "deterministic_fallback"
    assert result["answer"]["decision"]["accepted_identity"] is None


def test_numeric_citations_respect_display_precision(cfg):
    engine = FakeEngine(cfg)
    evidence = {"angle": {"value": 31.263424576, "span": None}}
    answer = {
        "summary": "Rounded measured angle",
        "claims": [{"text": "Angle 31.3 degrees", "evidence_ids": ["angle"]}],
        "decision": engine.result["decision"],
    }
    assert verify_answer(answer, engine.result, evidence)
    answer["claims"][0]["text"] = "Angle 31.8 degrees"
    with pytest.raises(ValueError, match="Numeric"):
        verify_answer(answer, engine.result, evidence)


def test_local_boundary_upload_job_playback(cfg):
    engine = FakeEngine(cfg)
    app = create_app(cfg, engine)
    client = app.test_client()
    assert client.get("/", headers={"Host": "remote.example"}).status_code == 403
    assert client.get("/").status_code == 200
    assert client.post("/api/learning", json={"enabled": True}).status_code == 403
    headers = {"X-Meikural-Token": app.extensions["v3"]["token"]}
    response = client.post(
        "/api/analyses",
        data={"audio": (io.BytesIO(b"fixture"), "name.wav")},
        headers=headers,
    )
    assert response.status_code == 202
    job_id = response.json["job_id"]
    for _ in range(50):
        job = client.get("/api/jobs/" + job_id).json
        if job["state"] == "complete":
            break
        time.sleep(0.01)
    assert job["state"] == "complete"
    assert (
        client.get(
            "/api/audio/" + engine.result["analysis_id"], headers={"Range": "bytes=0-2"}
        ).status_code
        == 206
    )
    assert client.get("/api/jobs/../../escape").status_code == 404
    app.extensions["v3"]["pool"].shutdown()


def test_feedback_optin_and_protected_source(cfg):
    engine = FakeEngine(cfg)
    ledger = Ledger(cfg, engine)
    body = {
        "analysis_id": engine.result["analysis_id"],
        "reviewer": "Fixture reviewer",
        "label_id": "a",
    }
    with pytest.raises(PermissionError):
        ledger.stage(body)
    ledger.enable(True)
    with pytest.raises(PermissionError, match="Protected"):
        ledger.stage(body)
    engine.result["protected"] = False
    with pytest.raises(ValueError, match="withheld"):
        ledger.stage(dict(body, label_id=None, new_label="Charukeshi"))
    identifier = ledger.stage(body)
    assert len(identifier) == 32
    with pytest.raises(PermissionError):
        ledger.consolidate([identifier], "reviewer", authorised=False)
    with pytest.raises(ValueError, match="complete non-smoke"):
        ledger.consolidate([identifier], "reviewer", authorised=True)


def test_job_cancellation_and_interrupted_job_recovery(cfg):
    from meikural_v3.common import save_json

    engine = FakeEngine(cfg)
    destination = output(cfg) / "jobs" / ("b" * 32 + ".json")
    save_json(destination, {"state": "running"})

    def slow(path, progress):
        for _ in range(100):
            progress("Working")
            time.sleep(0.005)
        return engine.result

    engine.analyse = slow
    app = create_app(cfg, engine)
    client = app.test_client()
    assert json.loads(destination.read_text())["state"] == "failed"
    headers = {"X-Meikural-Token": app.extensions["v3"]["token"]}
    response = client.post(
        "/api/analyses",
        data={"audio": (io.BytesIO(b"fixture"), "a.wav")},
        headers=headers,
    )
    identifier = response.json["job_id"]
    assert (
        client.post(
            f"/api/jobs/{identifier}/cancel", json={}, headers=headers
        ).status_code
        == 200
    )
    for _ in range(100):
        job = client.get(f"/api/jobs/{identifier}").json
        if job["state"] == "cancelled":
            break
        time.sleep(0.01)
    assert job["state"] == "cancelled"
    app.extensions["v3"]["pool"].shutdown()
