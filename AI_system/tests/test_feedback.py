import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import digest, file_hash, save_json
from ragsense.feedback.store import Store
from ragsense.models.head import Head
from ragsense.runtime import config, output


def fixture_store(tmp_path):
    cfg = config()
    cfg["output_root"] = str(tmp_path)
    cfg["device"] = "cpu"
    base = output(cfg, "combined")
    base.mkdir(parents=True)
    X = np.array([[1 if i % 2 == 0 else -1, 0, 0, 0] for i in range(16)], np.float32)
    rows = [
        {
            "inventory_id": str(i),
            "evidence_group": str(i),
            "label_id": "a" if i % 2 == 0 else "b",
            "role": "train" if i < 8 else "selection" if i < 12 else "calibration",
            "valid_duration_s": 30,
            "start_s": 0,
            "end_s": 30,
        }
        for i in range(16)
    ]
    np.savez_compressed(base / "development.npz", X=X)
    meta = {
        "identity": "fixture",
        "feature_protocol": "fixture",
        "labels": ["a", "b"],
        "names": {"a": "A", "b": "B"},
        "rows": rows,
        "group_roles": {str(i): r["role"] for i, r in enumerate(rows)},
        "npz_sha256": file_hash(base / "development.npz"),
    }
    save_json(base / "development.json", meta)
    np.savez_compressed(
        base / "model.npz",
        weight=np.array([[1, 0, 0, 0], [-1, 0, 0, 0]], np.float32),
        bias=np.zeros(2, np.float32),
        mean=np.zeros(4, np.float32),
        scale=np.ones(4, np.float32),
        centroids=np.array([[1, 0, 0, 0], [-1, 0, 0, 0]], np.float32),
    )
    manifest = {
        "architecture": "fixture",
        "npz_sha256": file_hash(base / "model.npz"),
        "labels": ["a", "b"],
        "names": {"a": "A", "b": "B"},
        "configuration": cfg,
        "feature_clip": 8,
        "selected_control": {"ridge_penalty": 0.1, "view": "full"},
        "class_parent_support": {"a": 4, "b": 4},
    }
    save_json(base / "model.json", manifest)
    engine = SimpleNamespace(
        base=base,
        head=Head(base),
        experiment="combined",
        catalog=SimpleNamespace(records={}),
    )
    store = Store(cfg, engine)
    store.set_learning(True)
    source = tmp_path / "new.wav"
    sf.write(source, np.sin(np.arange(24000) * 0.1) * 0.1, 24000)
    identifier = digest("fixture")[:24]
    folder = tmp_path / "analyses"
    folder.mkdir()
    result = {
        "id": identifier,
        "audio_path": str(source),
        "duration_s": 30,
        "input_identity": {"file_checksum": file_hash(source), "protected": False},
    }
    save_json(folder / (identifier + ".json"), result)
    np.savez_compressed(
        folder / (identifier + ".features.npz"),
        summary=np.array([[1, 0, 0, 0]], np.float32),
        start_s=np.array([0]),
        end_s=np.array([30]),
    )
    result["learning_features_sha256"] = file_hash(
        folder / (identifier + ".features.npz")
    )
    save_json(folder / (identifier + ".json"), result)
    feedback_id = store.stage(
        identifier,
        {
            "kind": "raag",
            "reviewer": "fixture reviewer",
            "label_id": "a",
            "start_s": 0,
            "end_s": 30,
        },
    )
    return store, feedback_id


def test_authorisation_and_protected_admission(tmp_path, monkeypatch):
    store, identifier = fixture_store(tmp_path)
    active = store.state()["active_release"]
    with pytest.raises(PermissionError):
        store.consolidate([identifier], "reviewer")
    monkeypatch.setattr(
        "ragsense.feedback.store.screen",
        lambda *a: {"status": "protected", "reason": "evaluation component"},
    )
    with pytest.raises(ValueError, match="admission"):
        store.consolidate([identifier], "reviewer", True)
    assert (
        store.state()["active_release"] == active
        and store.state()["feedback"][0]["status"] == "staged"
    )


def test_candidate_retraining_publication_and_rollback(tmp_path, monkeypatch):
    store, identifier = fixture_store(tmp_path)
    active = store.state()["active_release"]
    monkeypatch.setattr(
        "ragsense.feedback.store.screen",
        lambda *a: {
            "status": "screened_learning_candidate",
            "evidence_group": "new-independent-parent",
        },
    )
    report = store.consolidate([identifier], "reviewer", True)
    assert report["regression_passed"] and report["status"] == "published"
    assert store.state()["active_release"] == report["id"]
    assert (store.active_path() / "calibration.json").exists()
    assert store.state()["feedback"][0]["status"] == "consolidated"
    with pytest.raises(ValueError, match="Roll back"):
        store.withdraw([identifier], "reviewer", True)
    store.rollback(active, "reviewer", True)
    assert store.state()["active_release"] == active
    store.withdraw([identifier], "reviewer", True)
    assert store.state()["feedback"][0]["status"] == "withdrawn"
    with pytest.raises(ValueError, match="withdrawn"):
        store.rollback(report["id"], "reviewer", True)


def test_review_notes_do_not_silently_become_model_updates(tmp_path):
    store, _ = fixture_store(tmp_path)
    identifier = digest("fixture")[:24]
    note = store.stage(
        identifier, {"kind": "sa", "reviewer": "fixture reviewer", "frequency_hz": 140}
    )
    with pytest.raises(ValueError, match="raag-label feedback only"):
        store.consolidate([note], "reviewer", True)


def test_failed_regression_preserves_active_release(tmp_path, monkeypatch):
    store, identifier = fixture_store(tmp_path)
    active = store.state()["active_release"]
    monkeypatch.setattr(
        "ragsense.feedback.store.screen",
        lambda *args: {
            "status": "screened_learning_candidate",
            "evidence_group": "new-independent-parent",
        },
    )
    calls = []

    def scores(*args):
        calls.append(1)
        return {
            "accuracy": 1.0 if len(calls) == 1 else 0.0,
            "macro_f1": 1.0 if len(calls) == 1 else 0.0,
        }

    monkeypatch.setattr("ragsense.feedback.store.metrics", scores)
    report = store.consolidate([identifier], "reviewer", True)
    assert report["status"] == "rejected_regression"
    assert store.state()["active_release"] == active
    assert store.state()["feedback"][0]["status"] == "staged"


def test_changed_decision_settings_cannot_reuse_old_calibration(tmp_path):
    from ragsense.models.calibration import fit

    store, _ = fixture_store(tmp_path)
    cfg = store.cfg
    base = store.engine.base
    save_json(
        base / "calibration.json",
        {"model_sha256": file_hash(base / "model.json"), "status": "fixture"},
    )
    cfg["decision"]["maximum_ood_false_known"] = 0.2
    with pytest.raises(ValueError, match="Calibration settings changed"):
        fit(cfg, "combined")


@pytest.mark.parametrize(
    "splits,groups,status,message",
    [
        (["validation"], ["parent-a"], "protected", "reserved role(s): validation"),
        (
            ["train", "validation"],
            ["parent-a", "parent-b"],
            "protected",
            "reserved role(s): validation",
        ),
        (
            ["train", "train"],
            ["parent-a", "parent-b"],
            "review_required",
            "2 different recording groups",
        ),
        (
            ["train"],
            ["parent-a"],
            "screened_learning_candidate",
            "not certified independence",
        ),
    ],
)
def test_fingerprint_screen_explains_admission(
    tmp_path, monkeypatch, splits, groups, status, message
):
    from ragsense.feedback.screen import screen

    fp = tmp_path / "fingerprint.bin"
    np.arange(4096, dtype="<u4").tofile(fp)
    fingerprint = {"path": str(fp), "sha256": file_hash(fp)}
    monkeypatch.setitem(
        sys.modules,
        "audit_saraga",
        SimpleNamespace(
            inspect_media=lambda *a: {
                "decode_ok": True,
                "audio_fingerprint": fingerprint,
            }
        ),
    )
    monkeypatch.setitem(
        sys.modules, "merge_sources", SimpleNamespace(find_subclip=lambda *a: None)
    )
    records = {
        str(i): {
            "inventory_id": "source-" + str(i),
            "audio_fingerprint": fingerprint,
            "combined_split": split,
            "leakage_group": group,
        }
        for i, (split, group) in enumerate(zip(splits, groups))
    }
    monkeypatch.setattr("ragsense.feedback.screen.inverted", lambda *a: {})
    monkeypatch.setattr(
        "ragsense.feedback.screen.tile_matches",
        lambda *a: [
            {"reference_index": i, "minimum_bit_error": 0.01, "tiles": 2}
            for i in range(len(records))
        ],
    )
    engine = SimpleNamespace(
        origin=lambda path: {
            "protected": False,
            "learning_eligibility": "unregistered",
            "file_checksum": "a" * 64,
            "evidence_group": "new-parent",
        },
        external=None,
        catalog=SimpleNamespace(records=records, allowed=lambda r: True),
    )
    result = screen(tmp_path / "query.mp3", engine, tmp_path / "screen")
    assert result["status"] == status and message in result["reason"]
    assert [m["experiment_split"] for m in result["matches"]] == splits
    if status == "protected":
        assert "source-" in result["reason"] and "cannot train" in result["reason"]
