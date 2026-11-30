"""Repair malformed model JSON without rewriting it or weakening evidence checks."""

import json

from meikural import evaluation
from meikural.common import digest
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
    model = Replies(bad, bad, bad)
    result = evaluation.single_vlm(model, {"E0001": {"result": {"hz": 110}}})
    assert result["status"] == "error" and len(result["attempts"]) == 3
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


def test_studio_default_still_allows_real_scope_clarification():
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
    for name in ("evaluation.py", "orchestrator.py", "llm.py", "tools.py"):
        (root / "meikural" / name).write_text("fixture")
    prompt = root / "prompts/master.txt"
    prompt.write_text("first")
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    before = digest(evaluation.evaluation_protocol())
    prompt.write_text("changed")
    assert digest(evaluation.evaluation_protocol()) != before
