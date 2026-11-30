"""Repair malformed model JSON without rewriting it or weakening evidence checks."""

import json

from meikural import evaluation
from meikural.common import config, digest
from meikural.orchestrator import Orchestrator
from meikural.registry import Registry
from meikural.tools import Tools


class Replies:
    def __init__(self, *values):
        self.values = iter(values)
        self.contexts = []

    def reply(self, system, context, images=None):
        self.contexts.append(context)
        return json.dumps(next(self.values))


def final():
    return {
        "type": "finalise",
        "status": "insufficient_evidence",
        "conclusion": "Identity is unsupported.",
        "candidates": [],
        "evidence_ids": [],
        "limitations": ["Fixture only"],
    }


def test_single_repairs_type_status_with_a_new_model_call():
    wrong = dict(final(), type="insufficient_evidence")
    model = Replies(wrong, final())
    result = evaluation.single_vlm(model, {})
    assert result["status"] == "ok" and len(result["attempts"]) == 2
    assert result["attempts"][0]["model_output"] == json.dumps(wrong)
    assert "validation_error" in result["attempts"][0]
    assert model.contexts[1]["history"][-1]["role"] == "user"


def test_single_does_not_accept_unsupported_numbers_or_citations():
    bad = dict(
        final(),
        status="tentative",
        conclusion="Tonic is 999 Hz.",
        evidence_ids=["E0001"],
    )
    allowed = config()["investigation"]["json_retries"] + 1
    model = Replies(*[bad] * allowed)
    result = evaluation.single_vlm(model, {"E0001": {"result": {"hz": 110}}})
    assert result["status"] == "error" and len(result["attempts"]) == allowed
    assert all(
        "Unsupported numeric" in a["validation_error"] for a in result["attempts"]
    )


def test_noninteractive_run_rejects_user_requests_then_finalises():
    ask = {"type": "request_user_input", "question": "Which raag do you prefer?"}
    model = Replies(ask, final())
    result = Orchestrator(Tools(Registry()), model).run(
        "hf-2c27fa7321d20f2802883193",
        "Fixture noninteractive run",
        allow_user_input=False,
    )
    assert result["state"] == "complete"
    assert result["allow_user_input"] is False
    assert any(
        "Noninteractive" in t.get("validation_error", "") for t in result["trace"]
    )


def test_orchestrator_default_still_allows_real_scope_clarification():
    model = Replies(
        {"type": "request_user_input", "question": "Which interval should I inspect?"}
    )
    result = Orchestrator(Tools(Registry()), model).run(
        "hf-2c27fa7321d20f2802883193", "Fixture interactive run"
    )
    assert result["state"] == "needs_user"


def test_evaluation_source_or_prompt_change_invalidates_cache(tmp_path, monkeypatch):
    root = tmp_path / "AI_system_v4"
    (root / "meikural").mkdir(parents=True)
    (root / "prompts").mkdir()
    for name in (
        "evaluation.py",
        "orchestrator.py",
        "coverage.py",
        "llm.py",
        "tools.py",
    ):
        (root / "meikural" / name).write_text("fixture")
    prompt = root / "prompts/master.txt"
    prompt.write_text("first")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    before = digest(evaluation.evaluation_protocol())
    prompt.write_text("changed")
    assert digest(evaluation.evaluation_protocol()) != before


def test_studio_one_click_investigation_finishes_without_confirmation():
    import time

    from meikural.studio import create_app

    model = Replies(
        {"type": "request_user_input", "question": "Should I proceed?"}, final()
    )
    app = create_app(model=model)
    client = app.test_client()
    try:
        response = client.post(
            "/api/investigate",
            json={
                "pid": "hf-2c27fa7321d20f2802883193",
                "space": "muq",
                "question": "Inspect this prepared recording.",
            },
            headers={"X-V4-Token": app.extensions["v4"]["token"]},
        )
        assert response.status_code == 202
        for _ in range(100):
            job = client.get("/api/jobs/" + response.get_json()["job_id"]).get_json()
            if job["state"] not in ("queued", "running"):
                break
            time.sleep(0.01)
        assert job["state"] == "complete"
        assert job["result"]["state"] == "complete"
        assert job["result"]["allow_user_input"] is False
    finally:
        app.extensions["v4"]["executor"].shutdown(wait=True)


def test_autonomous_agents_cannot_stage_corrections():
    import pytest

    tools = Tools(Registry())
    assert "stage_correction" not in {s["name"] for s in tools.schemas("master")}
    with pytest.raises(ValueError, match="explicit human UI action"):
        tools.call(
            "stage_correction",
            {
                "pid": "hf-00ac0a4488dc955f17436c3f",
                "interval": [10.0, 20.0],
                "label": "not_a_human_label",
            },
            role="master",
        )


def test_acoustic_worker_cannot_measure_a_different_recording():
    pid = "hf-00ac0a4488dc955f17436c3f"
    model = Replies(
        {
            "type": "dispatch",
            "agent": "acoustic",
            "objective": "Read query metadata",
            "arguments": {},
        },
        {
            "type": "tool_call",
            "name": "audio_info",
            "arguments": {"pid": "hf-2c27fa7321d20f2802883193"},
        },
        {"type": "tool_call", "name": "audio_info", "arguments": {"pid": pid}},
        {
            "type": "specialist_result",
            "observations": [
                {"statement": "Query metadata read", "evidence_ids": ["E0001"]}
            ],
        },
        dict(final(), evidence_ids=["E0001"]),
    )
    result = Orchestrator(Tools(Registry()), model).run(
        pid, "Query scope fixture", allow_user_input=False
    )
    assert result["state"] == "complete" and result["tool_calls"] == 1
    assert result["evidence"]["E0001"]["arguments"]["pid"] == pid
    assert any(
        "selected query pid" in entry.get("validation_error", "")
        for entry in result["trace"]
    )
