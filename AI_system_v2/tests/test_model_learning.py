import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from meikural_v2.acquisition import suggestions
from meikural_v2.common import config, file_hash, save_json
from meikural_v2.learning import Ledger
from meikural_v2.model import Model
from meikural_v2.train import fit_control


def test_cpu_fit_and_portable_reload(tmp_path):
    cfg = config()
    cfg["device"] = "cpu"
    cfg["training"].update(epochs=2, hidden=16, batch_size=4)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(16, 8)).astype(np.float32)
    rows = [
        {
            "role": "train" if i < 8 else "selection",
            "label_id": "a" if i % 2 == 0 else "b",
            "inventory_id": str(i),
            "evidence_group": str(i),
            "valid_duration_s": 10,
            "start_s": 0,
            "end_s": 10,
        }
        for i in range(16)
    ]
    folder = tmp_path / "model"
    logits, _meta = fit_control(
        cfg, "pitch_mlp", X, rows, ["a", "b"], {"a": "A", "b": "B"}, folder
    )
    restored = Model(folder)
    assert np.allclose(logits, restored.logits(X), atol=1e-6)
    assert np.allclose(restored.scores(X).sum(axis=1), 1)
    with pytest.raises(ValueError):
        restored.logits(np.full((1, 8), np.nan, np.float32))
    with (folder / "weights.npz").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        Model(folder)


def fixture_ledger(tmp_path):
    cfg = config()
    cfg["artifact_root"] = str(tmp_path)
    base = tmp_path / "models"
    base.mkdir()
    model = SimpleNamespace(labels=["a", "b"], names={"a": "A", "b": "B"})
    engine = SimpleNamespace(
        base=base, model=model, catalog=SimpleNamespace(records={})
    )
    ledger = Ledger(cfg, engine)
    source = tmp_path / "source.wav"
    source.write_bytes(b"fixture source")
    folder = tmp_path / "analyses"
    folder.mkdir()
    identifier = "a" * 24
    result = {
        "duration_s": 30,
        "file_checksum": file_hash(source),
        "audio_path": str(source),
    }
    save_json(folder / (identifier + ".json"), result)
    return cfg, ledger, identifier


def test_staging_authorisation_and_withdrawal(tmp_path):
    _cfg, ledger, identifier = fixture_ledger(tmp_path)
    with pytest.raises(PermissionError):
        ledger.stage(identifier, {"reviewer": "Reviewer", "label_id": "a"})
    ledger.enable(True)
    with pytest.raises(ValueError):
        ledger.stage(identifier, {"reviewer": "", "label_id": "a"})
    with pytest.raises(ValueError):
        ledger.stage("../private", {"reviewer": "Reviewer", "label_id": "a"})
    with pytest.raises(ValueError):
        ledger.stage(identifier, {"reviewer": "Reviewer", "label_id": "a", "end_s": 31})
    feedback = ledger.stage(identifier, {"reviewer": "Reviewer", "label_id": "a"})
    assert ledger.state()["feedback"][0]["status"] == "staged"
    with pytest.raises(PermissionError):
        ledger.consolidate([feedback], "Reviewer")
    with pytest.raises(PermissionError):
        ledger.rollback("base", "Reviewer")
    with pytest.raises(PermissionError):
        ledger.withdraw([feedback], "Reviewer")
    ledger.withdraw([feedback], "Reviewer", True)
    assert (
        ledger.state()["feedback"][0]["status"] == "withdrawn"
        and ledger.state()["active"] == "base"
    )
    with pytest.raises(TypeError):
        ledger.enable("true")


def test_provisional_concept_is_explicit_and_reserved_names_blocked(tmp_path):
    _cfg, ledger, identifier = fixture_ledger(tmp_path)
    ledger.enable(True)
    ledger.engine.catalog.records = {
        "sealed": {"final_label": {"name_canonical": "Protected raag"}}
    }
    with pytest.raises(ValueError, match="Existing or withheld"):
        ledger.stage(
            identifier, {"reviewer": "Reviewer", "new_label": "Protected raag"}
        )
    ledger.stage(
        identifier, {"reviewer": "Reviewer", "new_label": "Human reviewed new concept"}
    )
    payload = ledger.state()["feedback"][0]["payload"]
    assert payload["label_id"].startswith("user-provisional:") and payload["new_label"]


def test_review_priority_excludes_protected_and_duplicate_audio():
    def result(identifier, protected=False):
        return {
            "id": identifier,
            "file_checksum": identifier,
            "protected_for_learning": protected,
            "audio_path": "a.mp3",
            "ranking": [
                {"label_id": "a", "score": 0.5},
                {"label_id": "b", "score": 0.5},
            ],
            "windows": [{"top_raag": "A"}, {"top_raag": "B"}],
        }

    queue = suggestions([result("test", True), result("new"), result("new")])
    assert len(queue) == 1 and queue[0]["id"] == "new" and queue[0]["priority"] > 1


def test_replay_release_regression_rollback_and_protected_refusal(
    tmp_path, monkeypatch
):
    import meikural_v2.train as trainer

    cfg = config()
    cfg["artifact_root"] = str(tmp_path)
    cfg["device"] = "cpu"
    cfg["training"].update(epochs=2, hidden=16, batch_size=4, controls=["pitch_mlp"])
    cfg["feedback"]["maximum_regression_drop"] = 1.0
    X = np.zeros((16, 724), np.float32)
    X[:, 0] = np.tile([1, -1], 8)
    M = np.zeros((16, 4096), np.float32)
    source = tmp_path / "new.wav"
    source.write_bytes(b"new independent fixture")
    rows = [
        {
            "role": "train" if i < 8 else "selection" if i < 12 else "calibration",
            "label_id": "a" if i % 2 == 0 else "b",
            "inventory_id": str(i),
            "evidence_group": str(i),
            "valid_duration_s": 30,
            "start_s": 0,
            "end_s": 30,
            "source_path": str(source),
            "file_checksum": file_hash(source),
        }
        for i in range(16)
    ]

    def matrix(cfg):
        return (
            X.copy(),
            M.copy(),
            [dict(r) for r in rows],
            {"labels": ["a", "b"], "names": {"a": "A", "b": "B"}},
            [],
        )

    monkeypatch.setattr(trainer, "matrix", matrix)
    report = trainer.train(cfg)
    base = tmp_path / "models"
    engine = SimpleNamespace(
        base=base,
        model=Model(base / "pitch_mlp"),
        release=report,
        catalog=SimpleNamespace(records={}),
    )
    ledger = Ledger(cfg, engine)
    ledger.enable(True)
    folder = tmp_path / "analyses"
    folder.mkdir()
    identifier = "b" * 24
    features = folder / (identifier + ".features.npz")
    np.savez_compressed(
        features, X=X[:1], M=M[:1], start_s=np.array([0]), end_s=np.array([30])
    )
    save_json(
        folder / (identifier + ".json"),
        {
            "duration_s": 30,
            "audio_path": str(source),
            "file_checksum": file_hash(source),
            "feature_protocol": report["feature_protocol"],
            "learning_features_sha256": file_hash(features),
        },
    )
    feedback = ledger.stage(identifier, {"reviewer": "Reviewer", "label_id": "a"})
    monkeypatch.setattr(
        "meikural_v2.learning.screen",
        lambda *a: {"status": "protected", "reason": "validation overlap"},
    )
    with pytest.raises(ValueError, match="validation overlap"):
        ledger.consolidate([feedback], "Reviewer", True)
    assert (
        ledger.state()["active"] == "base"
        and ledger.state()["feedback"][0]["status"] == "staged"
    )
    monkeypatch.setattr(
        "meikural_v2.learning.screen",
        lambda *a: {
            "status": "screened_learning_candidate",
            "evidence_group": "new-parent",
        },
    )
    # Corpus loading is not part of this isolated release test; the fitted numeric model is real.
    monkeypatch.setattr("meikural_v2.engine.Engine", lambda *a: None)
    published = ledger.consolidate([feedback], "Reviewer", True)
    assert (
        published["status"] == "published"
        and ledger.state()["active"] == published["id"]
    )
    release_path = ledger.active_path()
    marker = json.loads((release_path / "COMPLETE").read_text())
    assert marker["episodes_sha256"] == file_hash(release_path / "episodes.jsonl")
    assert json.loads((release_path / "release.json").read_text())["training_rows"] == 9
    with pytest.raises(ValueError, match="Roll back"):
        ledger.withdraw([feedback], "Reviewer", True)
    ledger.rollback("base", "Reviewer", True)
    ledger.withdraw([feedback], "Reviewer", True)
    with pytest.raises(ValueError, match="withdrawn"):
        ledger.rollback(published["id"], "Reviewer", True)
    cfg["feedback"]["maximum_regression_drop"] = 0
    second = ledger.stage(identifier, {"reviewer": "Reviewer", "label_id": "a"})

    def failed_train(*args, **kwargs):
        Path(kwargs["target"]).mkdir(parents=True)
        return {
            "metrics": {
                role: {"accuracy": 0.0, "macro_recall": 0.0}
                for role in ["selection", "calibration"]
            }
        }

    monkeypatch.setattr("meikural_v2.learning.train", failed_train)
    with pytest.raises(ValueError, match="regression"):
        ledger.consolidate([second], "Reviewer", True)
    assert ledger.state()["active"] == "base"
    assert (
        next(r for r in ledger.state()["feedback"] if r["id"] == second)["status"]
        == "staged"
    )


def test_group_scoring_uses_the_same_overlap_weights_as_inference():
    from meikural_v2.scoring import duration_weights, group_scores, wilson_lower

    scores = np.array([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]])
    rows = [
        {
            "inventory_id": "one",
            "evidence_group": "parent",
            "role": "calibration",
            "label_id": "a",
            "start_s": s,
            "end_s": e,
        }
        for s, e in [(0, 30), (15, 45), (30, 60)]
    ]
    expected = np.average(
        scores, axis=0, weights=duration_weights([0, 15, 30], [30, 45, 60])
    )
    assert np.allclose(group_scores(scores, rows, "calibration")[0]["scores"], expected)
    assert wilson_lower(0, 0) == 0 and wilson_lower(10, 10) < 1
    with pytest.raises(ValueError):
        duration_weights([1], [0])
