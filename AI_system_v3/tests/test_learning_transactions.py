from pathlib import Path

import pytest
from meikural_v3.common import output, save_json
from meikural_v3.learning import Ledger, active_path
from test_reasoning_server import FakeEngine


@pytest.fixture
def learning(cfg, monkeypatch):
    import meikural_v3.engine as engines
    import meikural_v3.learning as module
    from meikural_v3 import evaluation, geometry, training

    cfg["smoke"] = False
    engine = FakeEngine(cfg)
    engine.result["protected"] = False
    engine.release = {
        "identity": "base",
        "smoke": False,
        "learning_ids": [],
        "fit_groups": ["old"],
        "extra_rows": [],
    }
    engine.registry.assert_external_stable = lambda: None
    engine.features = type("Features", (), {"validate": lambda self, receipt: None})()
    engine.base.mkdir()
    save_json(engine.base / "release.json", dict(engine.release, config=cfg))
    receipt = output(cfg) / "receipt.json"
    save_json(receipt, {"duration_s": engine.result["duration_s"]})
    old_saved = engine.saved
    engine.saved = lambda identifier, private=False: (
        {"path": str(engine.path), "receipt": str(receipt)}
        if private
        else old_saved(identifier)
    )
    ledger = Ledger(cfg, engine)
    ledger.enable(True)
    identifier = ledger.stage(
        {
            "analysis_id": engine.result["analysis_id"],
            "reviewer": "Fixture reviewer",
            "label_id": "a",
        }
    )
    state = {"passing": True, "fit_called": False, "disable_during_fit": False}

    def fit(candidate_cfg, target=None, extra=None, teacher=None):
        state["fit_called"] = True
        target.mkdir(parents=True)
        save_json(
            target / "release.json",
            {
                "identity": "candidate",
                "config": candidate_cfg,
                "learning_ids": [r["feedback_id"] for r in extra],
                "extra_rows": extra,
            },
        )
        if state["disable_during_fit"]:
            ledger.enable(False)

    def evaluate(cfg, base=None):
        value = 0.8 if Path(base) == engine.base or state["passing"] else 0.1
        return {"top1": value, "macro_recall": value, "failures": []}

    monkeypatch.setattr(training, "fit", fit)
    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    monkeypatch.setattr(evaluation, "build_memory", lambda *args: {})
    monkeypatch.setattr(evaluation, "calibrate", lambda *args: {})
    monkeypatch.setattr(geometry, "build_geometry", lambda *args: {})
    monkeypatch.setattr(engines, "Engine", lambda *args: None)
    monkeypatch.setattr(
        module,
        "screen",
        lambda *args: {
            "status": "screened_learning_candidate",
            "evidence_group": "new-parent",
            "reason": "fixture",
            "audio_fingerprint": {"path": "fixture", "sha256": "fixture"},
        },
    )
    return cfg, ledger, engine, identifier, state


def test_activation_rollback_withdrawal_is_reversible(learning):
    cfg, ledger, engine, identifier, state = learning
    result = ledger.consolidate([identifier], "Reviewer", True)
    assert state["fit_called"]
    assert active_path(cfg) == Path(result["active"])
    with pytest.raises(ValueError, match="unaffected"):
        ledger.withdraw(identifier, "Reviewer", True)
    ledger.rollback("base", "Reviewer", True)
    assert active_path(cfg) == engine.base
    ledger.withdraw(identifier, "Reviewer", True)
    with pytest.raises(ValueError, match="withdrawn"):
        ledger.rollback("candidate", "Reviewer", True)


def test_regression_failure_keeps_base(learning):
    cfg, ledger, engine, identifier, state = learning
    state["passing"] = False
    with pytest.raises(ValueError, match="failed regression"):
        ledger.consolidate([identifier], "Reviewer", True)
    assert active_path(cfg) == engine.base
    assert ledger.state()["feedback"][0]["status"] == "staged"


def test_optout_during_fit_prevents_activation(learning):
    cfg, ledger, engine, identifier, state = learning
    state["disable_during_fit"] = True
    with pytest.raises(ValueError, match="permissions"):
        ledger.consolidate([identifier], "Reviewer", True)
    assert active_path(cfg) == engine.base


def test_protected_screen_stops_before_fit(learning, monkeypatch):
    import meikural_v3.learning as module

    cfg, ledger, engine, identifier, state = learning
    monkeypatch.setattr(
        module,
        "screen",
        lambda *args: {"status": "protected", "reason": "validation excerpt"},
    )
    with pytest.raises(PermissionError, match="validation excerpt"):
        ledger.consolidate([identifier], "Reviewer", True)
    assert not state["fit_called"]
    assert active_path(cfg) == engine.base


def test_changed_reviewed_audio_stops_before_fit(learning):
    _cfg, ledger, engine, identifier, state = learning
    engine.path.write_bytes(b"changed content")
    with pytest.raises(ValueError, match="changed"):
        ledger.consolidate([identifier], "Reviewer", True)
    assert not state["fit_called"]
