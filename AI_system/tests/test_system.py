import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.feedback.screen import screen
from ragsense.inference.temporal import duration_decode, timeline
from ragsense.models.calibration import decide, false_known_threshold
from ragsense.music.annotations import parse_interval
from ragsense.music.melody import extract_pitch, tuning_consensus
from ragsense.music.phrases import dtw_cost
from ragsense.music.validation import pitch_errors
from ragsense.runtime import config


def test_calibration_false_known_gate_and_sparse_support():
    values = np.array([0.1, 0.2, 0.2, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 0.999])
    threshold = false_known_threshold(values, 0.1)
    assert np.mean(values > threshold) <= 0.1
    head = SimpleNamespace(
        labels=["a", "b"], manifest={"class_parent_support": {"a": 3, "b": 1}}
    )
    calibration = {
        "status": "fitted_development",
        "minimum_top_score_exclusive": 0.6,
        "minimum_centroid_similarity": 0.7,
        "known_class_support": {"a": 2},
    }
    cfg = config()["decision"]
    assert (
        decide([0.8, 0.2], 0.9, head, calibration, cfg)["state"]
        == "supported_model_hypothesis"
    )
    assert decide([0.4, 0.6], 0.9, head, calibration, cfg)["state"] == "unmatched"
    calibration["status"] = "insufficient_groups"
    assert (
        decide([0.9, 0.1], 0.9, head, calibration, cfg)["state"]
        == "unvalidated_candidate"
    )
    with pytest.raises(ValueError):
        false_known_threshold([np.nan], 0.1)


def test_timeline_resolves_overlap_and_preserves_gaps():
    windows = [
        {"start_s": 0, "end_s": 30, "scores": [1, 0]},
        {"start_s": 15, "end_s": 45, "scores": [0, 1]},
    ]
    rows = timeline(windows, ["a", "b"], 15, 15, 1)
    assert sum(r["end_s"] - r["start_s"] for r in rows) == 45
    assert rows[1]["scores"] == [0.5, 0.5]
    gap = timeline(
        [
            {"start_s": 0, "end_s": 5, "scores": [1, 0]},
            {"start_s": 15, "end_s": 20, "scores": [0, 1]},
        ],
        ["a", "b"],
        5,
        5,
        1,
    )
    assert gap[1]["state"] == "insufficient_audio" and "temporal_label" not in gap[1]
    assert (
        duration_decode(
            np.array([[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.1]]), 3, 1
        )
        == [0] * 5
    )


def test_unfamiliar_annotation_flag_and_contour_comparison():
    assert parse_interval("1\t0.5\t2\tGr") == (1, 0.5, 2, "Gr")
    with pytest.raises(ValueError):
        parse_interval("1\t2\t-3\tGr")
    curve = np.linspace(0, 300, 20).astype(np.float32)
    assert dtw_cost(curve, curve, 0.2) == pytest.approx(0)
    assert dtw_cost(curve, curve + 1200, 0.2) > 1000
    assert dtw_cost(curve, curve + 1200, 0.2, True) == pytest.approx(0, abs=1e-4)


def test_synthetic_pitch_and_tonic_candidates_are_not_probabilities():
    cfg = config()["melody"]
    sr = cfg["sample_rate"]
    t = np.arange(3 * sr) / sr
    audio = sum(0.12 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 7)).astype(
        np.float32
    )
    times, pitch, confidence = extract_pitch(audio, cfg)
    valid = pitch > 0
    assert len(times) == len(pitch) == len(confidence)
    assert np.median(pitch[valid]) == pytest.approx(220, abs=3)
    assert (
        confidence[valid].max() < 0.5
    )  # A valid tone demonstrates why .5 was an invalid probability assumption.
    tuning = tuning_consensus([110, 111, 220])
    assert tuning["selected_hz"] == pytest.approx(110.5, abs=1)
    assert tuning["calibrated_confidence"] is None and len(tuning["candidates"]) == 2


def test_protected_input_never_reaches_fingerprint_admission(tmp_path):
    engine = SimpleNamespace(
        origin=lambda path: {
            "protected": True,
            "learning_eligibility": "protected_evaluation_or_quarantined",
        }
    )
    result = screen(tmp_path / "not-read.mp3", engine, tmp_path / "no-artifacts")
    assert result["status"] == "protected" and not (tmp_path / "no-artifacts").exists()


def test_independent_pitch_metrics_keep_octave_and_voicing_errors_separate():
    result = pitch_errors([100, 100, 0], [100, 200, 100])
    assert result["raw_pitch_accuracy_50_cents"] == 0.5
    assert result["chroma_accuracy_50_cents"] == 1.0
    assert result["octave_error_frames"] == 1
    assert result["voicing_precision"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        pitch_errors([100], [float("nan")])


def test_new_audio_in_a_protected_folder_cannot_enter_learning(tmp_path):
    from ragsense.inference.engine import Engine

    engine = Engine.__new__(Engine)
    engine.by_checksum = {}
    engine.extra_episodes = []
    engine.external = {"assets": []}
    engine.external_cfg = {"root": str(tmp_path / "evaluation")}
    engine.experiment = "combined"
    path = tmp_path / "evaluation/new-performance.wav"
    path.parent.mkdir()
    path.write_bytes(b"new source not in the old manifest")
    identity = engine.origin(path)
    assert (
        identity["protected"]
        and identity["learning_eligibility"] == "protected_evaluation_or_quarantined"
    )
