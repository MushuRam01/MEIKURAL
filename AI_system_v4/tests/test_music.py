import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "AI_system_v4"), str(ROOT / "AI_system/src")]

from meikural import preprocessing as music
from scripts import prepare_music as launcher
from scripts.prepare_dataset import chunks_for


@pytest.fixture
def cfg():
    return json.loads((ROOT / "AI_system_v4/configs/dataset.json").read_text())


@pytest.fixture
def settings():
    return json.loads((ROOT / "AI_system_v4/configs/music.json").read_text())


def test_global_sa_uses_all_unpadded_samples_and_never_source_tonic(cfg, settings):
    count = round(5.1 * 22050)
    audio = np.sin(np.arange(count) * 0.04).astype(np.float32) * 0.1
    seen = []
    result = music.estimate_global_tonic(
        audio, cfg, settings["tonic_fallback"], lambda x: seen.append(x.copy()) or 220
    )
    assert len(seen) == 1 and len(seen[0]) == count * 2
    assert result["hz"] == 220 and not result["provided_tonic_used"]
    assert result["observations"][0]["end_seconds"] == pytest.approx(5.1)
    assert result["status"] == "experimental_full_recording_estimate"


def test_tonic_failure_has_no_default_and_retries_require_agreement(cfg):
    audio = np.ones(5 * 22050, np.float32) * 0.1
    fallback = {
        "seconds": 1,
        "contexts": 3,
        "minimum_agreement": 2,
        "cluster_cents": 50,
    }
    values = iter([0, 110, 111, 300])
    result = music.estimate_global_tonic(audio, cfg, fallback, lambda x: next(values))
    assert 110 <= result["hz"] <= 111 and len(result["observations"]) == 3
    values = iter([0, 110, 200, 300])
    assert (
        music.estimate_global_tonic(audio, cfg, fallback, lambda x: next(values))["hz"]
        is None
    )
    silent = np.zeros(22050, np.float32)
    assert (
        music.estimate_global_tonic(silent, cfg, fallback, lambda x: 220)["hz"] is None
    )


def test_descriptor_keeps_missingness_and_never_transitions_across_blocks(settings):
    pcfg = dict(settings["pitch"], sample_rate=1000, hop_size=10)
    times = np.arange(400) / 100
    track = {
        "time_s": times,
        "pitch_hz": np.r_[np.full(200, 220), np.full(200, 220 * 2 ** (2 / 12))],
        "confidence": np.ones(400),
        "voiced": np.ones(400, bool),
        "block_id": np.r_[np.zeros(200), np.ones(200)],
    }
    result = music.melodic_descriptor(track, 220, settings["baseline"], pcfg)
    assert result["descriptor"].shape == (267,)
    assert result["descriptor_valid"].tolist() == [True, True, False]
    assert len(result["event_note"]) == 2
    track["block_id"][:] = 0
    joined = music.melodic_descriptor(track, 220, settings["baseline"], pcfg)
    assert joined["descriptor_valid"].all()
    assert np.linalg.norm(joined["descriptor"]) == pytest.approx(1)
    missing = music.melodic_descriptor(track, None, settings["baseline"], pcfg)
    assert not missing["descriptor_valid"].any() and np.isnan(missing["cents"]).all()


def test_real_stft_tail_masks_resume_and_payload_corruption(
    cfg, settings, tmp_path, monkeypatch
):
    import soundfile as sf

    source = tmp_path / "source.wav"
    audio = (
        0.1 * np.sin(2 * np.pi * 220 * np.arange(round(5.1 * 22050)) / 22050)
    ).astype(np.float32)
    sf.write(source, audio, 22050, subtype="FLOAT")
    row = {
        "performance_id": "one",
        "source_path": str(source),
        "audio_sha256": music.file_hash(source),
        "duration_seconds": 5.1,
        "total_samples": len(audio),
        "provided_tonic": {"hz": 999999},
    }
    chunks = chunks_for("one", len(audio), cfg)
    calls = []
    monkeypatch.setattr(
        music,
        "estimate_global_tonic",
        lambda *x: calls.append(1) or {"hz": 220, "status": "fixture"},
    )
    monkeypatch.setattr(
        music,
        "contour",
        lambda *x: (
            {
                "time_s": np.empty(0),
                "pitch_hz": np.empty(0),
                "confidence": np.empty(0),
                "voiced": np.empty(0, bool),
                "block_id": np.empty(0, int),
            },
            [],
        ),
    )
    cache = tmp_path / "cache"
    first = music.prepare_recording(
        row, chunks, cfg, settings, cache, "fixture", lambda msg: None
    )
    assert (
        music.prepare_recording(
            row, chunks, cfg, settings, cache, "fixture", lambda msg: None
        )
        == first
    )
    assert calls == [1] and first["chunks"][0]["tonic_hz"] == 220
    entry = first["chunks"][0]
    folder = cache / "recordings/one"
    data = music.load_payload(folder / entry["path"], entry["sha256"])
    assert data["stft"].shape == (240, 1292) and data["stft"].dtype == np.float16
    assert data["valid_frames"].sum() == 220 and not data["stft"][:, 220:].any()
    assert (
        np.isfinite(data["stft"]).all()
        and data["stft"].min() >= 0
        and data["stft"].max() <= 1
    )
    (folder / entry["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        music.prepare_recording(row, chunks, cfg, settings, cache, "fixture")


def test_no_sa_retains_absolute_inputs_and_no_fabricated_cnn(
    cfg, settings, tmp_path, monkeypatch
):
    import soundfile as sf

    audio = np.ones(5 * 22050, np.float32) * 0.1
    source = tmp_path / "no_annotations.wav"
    sf.write(source, audio, 22050, subtype="FLOAT")
    row = {
        "performance_id": "two",
        "source_path": str(source),
        "audio_sha256": music.file_hash(source),
        "duration_seconds": 5,
        "total_samples": len(audio),
    }
    monkeypatch.setattr(
        music, "estimate_global_tonic", lambda *x: {"hz": None, "status": "unavailable"}
    )
    track = {
        "time_s": np.arange(5.0),
        "pitch_hz": np.full(5, 220.0),
        "confidence": np.ones(5),
        "voiced": np.ones(5, bool),
        "block_id": np.zeros(5),
    }
    monkeypatch.setattr(music, "contour", lambda *x: (track, []))
    receipt = music.prepare_recording(
        row,
        chunks_for("two", len(audio), cfg),
        cfg,
        settings,
        tmp_path,
        "fixture",
        lambda msg: None,
    )
    entry = receipt["chunks"][0]
    data = music.load_payload(
        tmp_path / "recordings/two" / entry["path"], entry["sha256"]
    )
    assert (
        entry["status"] == "unavailable"
        and "stft" not in data
        and "onset_strength" in data
    )
    contour = music.load_payload(
        tmp_path / "recordings/two/contour.npz", receipt["files"]["contour.npz"]
    )
    assert np.all(contour["pitch_hz"] == 220) and np.isnan(contour["cents"]).all()


def test_fitting_index_requires_complete_coverage_and_excludes_selection(tmp_path):
    def fake(pid, role):
        return {
            "performance_id": pid,
            "eligible_for_fitting": role == "fit",
            "role": role,
            "parent_group_id": "parent-" + pid,
        }

    fitting, selection = fake("fit", "fit"), fake("selection", "selection")
    assert (
        launcher.build_baseline_memory(tmp_path, [fitting, selection], {})["status"]
        == "unavailable"
    )
    receipts = {}
    for row in (fitting, selection):
        path = tmp_path / "recordings" / row["performance_id"] / "contour.npz"
        music.atomic_npz(
            path,
            descriptor=np.ones(267, np.float32) / np.sqrt(267),
            descriptor_valid=np.ones(3, bool),
        )
        receipts[row["performance_id"]] = {
            "files": {"contour.npz": music.file_hash(path)},
            "chunks": [],
        }
        (path.parent / "receipt.json").write_text(
            json.dumps(receipts[row["performance_id"]])
        )
    result = launcher.build_baseline_memory(tmp_path, [fitting, selection], receipts)
    data = music.load_payload(tmp_path / result["path"], result["sha256"])
    assert data["performance_ids"].tolist() == ["fit"] and data[
        "parent_group_ids"
    ].tolist() == ["parent-fit"]


def test_protected_bulk_roles_rejected_before_extraction(settings):
    bad = dict(settings, roles=["external_development"])
    with pytest.raises(ValueError, match="protected"):
        launcher.run(bad, SimpleNamespace())


def test_explicit_protected_id_is_not_prepared(settings, monkeypatch):
    monkeypatch.setattr(
        launcher,
        "load_inputs",
        lambda cfg: (
            None,
            [{"performance_id": "external", "role": "external_development"}],
            {},
            {},
            {},
        ),
    )
    args = SimpleNamespace(roles=None, performance_id=["external"], limit=1)
    with pytest.raises(ValueError, match="protected performance IDs"):
        launcher.run(settings, args)


def test_missing_cnn_concept_is_reported_without_reducing_class_roster():
    rows = [
        {
            "performance_id": "one",
            "role": "fit",
            "eligible_for_fitting": True,
            "label_id": "A",
        },
        {
            "performance_id": "two",
            "role": "fit",
            "eligible_for_fitting": True,
            "label_id": "B",
        },
    ]
    receipts = {
        "one": {"chunks": [{"status": "ready"}]},
        "two": {"chunks": [{"status": "unavailable"}]},
    }
    report = launcher.cnn_support(rows, receipts)
    assert report["concepts"] == 2 and report["concepts_without_cnn"] == ["B"]
    assert report["status"] == "incomplete_or_missing_concept_support"
