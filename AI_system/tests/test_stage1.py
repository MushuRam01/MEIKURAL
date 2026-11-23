import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.audio.stream import count_samples, decoder_version, window_bounds, windows
from ragsense.common import digest, file_hash, load_config
from ragsense.data.stage1 import audit_splits, finalise
from ragsense.features.cache import FeatureCache, cache_identity, extract


@pytest.mark.parametrize(
    "seconds,expected",
    [(1, [0]), (15, [0]), (30, [0]), (45, [0, 15]), (70, [0, 15, 30, 45])],
)
def test_exact_window_stopping(seconds, expected):
    bounds = list(window_bounds(seconds * 10, 300, 150))
    assert [start / 10 for start, valid in bounds] == expected
    assert bounds[-1][0] + bounds[-1][1] == seconds * 10


def test_stream_matches_full_decode_and_keeps_overlap(tmp_path):
    path = tmp_path / "audio.wav"
    sr = 24000
    audio = (0.1 * np.sin(np.arange(sr * 41) * 0.03)).astype(np.float32)
    sf.write(path, np.column_stack([audio, audio]), sr, subtype="FLOAT")
    total = count_samples(path, sr)
    assert total == len(audio)
    result = list(windows(path, sr, total, 30 * sr, 15 * sr))
    assert [start for start, _ in result] == [0, 15 * sr]
    np.testing.assert_allclose(result[0][1], audio[: 30 * sr], atol=1e-7)
    np.testing.assert_allclose(result[1][1], audio[15 * sr :], atol=1e-7)


def test_actual_grouping_rules_are_deterministic_and_protect_test():
    cfg = load_config()
    cfg["approved_spelling_aliases"] = {}
    rows = []
    for i, duration in enumerate([30, 20, 5, 4, 1]):
        artist = {"mbid": f"artist{i}", "name": f"Artist {i}"}
        rows.append(
            {
                "inventory_id": f"saraga{i}",
                "source_dataset": "saraga_hindustani_1.5",
                "raag_labels": [
                    {
                        "name_raw": "Jog",
                        "name_canonical": "Jog",
                        "uuid": "jog",
                        "concept_id": "jog",
                    }
                ],
                "lead_artists": [artist],
                "vocal_artists": [artist],
                "album_artists": [artist],
                "all_artists": [artist],
                "leakage_group": f"saraga{i}",
                "parent_recording_id": f"saraga{i}",
                "duration_seconds": duration,
                "data_role": "learning_pool",
                "source_split": None,
                "decode_ok": True,
            }
        )
    for i, split in enumerate(["train", "test"]):
        rows.append(
            {
                "inventory_id": f"hf{i}",
                "source_dataset": "hf-fixture",
                "raag_labels": [
                    {"name_raw": "Jog", "name_canonical": "Jog", "concept_id": "jog"}
                ],
                "leakage_group": f"hf{i}",
                "parent_recording_id": f"youtube:{i}",
                "duration_seconds": 10,
                "data_role": "evaluation_only" if split == "test" else "learning_pool",
                "source_split": split,
                "decode_ok": True,
            }
        )
    a = finalise(copy.deepcopy(rows), cfg)
    b = finalise(copy.deepcopy(list(reversed(rows))), cfg)
    assert {
        r["inventory_id"]: (r["split_group"], r["primary_split"], r["combined_split"])
        for r in a
    } == {
        r["inventory_id"]: (r["split_group"], r["primary_split"], r["combined_split"])
        for r in b
    }
    assert all(
        not r["combined_fit_eligible"] for r in a if r["data_role"] == "evaluation_only"
    )
    assert all(
        not r["primary_fit_eligible"]
        for r in a
        if r["source_dataset"] != "saraga_hindustani_1.5"
    )
    bad = copy.deepcopy(a)
    protected = next(r for r in bad if r["data_role"] == "evaluation_only")
    protected["combined_fit_eligible"] = True
    with pytest.raises(ValueError, match="Protected test"):
        audit_splits(bad, cfg)


def test_atomic_cache_resume_identity_corruption_and_failure(tmp_path):
    chunk = {
        "chunk_id": "c",
        "inventory_id": "a",
        "file_checksum": "hash",
        "start_sample": 0,
        "valid_samples": 24000,
        "window_samples": 720000,
        "sample_rate": 24000,
        "valid_duration_s": 1,
        "right_padding_samples": 696000,
    }
    protocol = {"frame_rate": 25, "model_revision": "test"}
    cache = FeatureCache(tmp_path, protocol, 0, 1)
    assert cache.get(chunk) is None
    key = cache_identity(chunk, protocol)
    folder = tmp_path / key[:2] / key
    folder.mkdir(parents=True)
    (folder / "features.npz").write_bytes(b"interrupted")
    assert cache.get(chunk) is None
    features = {
        "summary": np.ones(8, dtype=np.float32),
        "tokens": np.ones((2, 25, 2), dtype=np.float32),
        "trajectory": np.ones((1, 4), dtype=np.float32),
        "trajectory_valid_duration_s": np.array([1], dtype=np.float32),
        "gain": 1.0,
    }
    cache.put(chunk, features)
    assert cache.get(chunk)["status"] == "ok"
    assert (
        FeatureCache(tmp_path, dict(protocol, model_revision="different"), 0, 1).get(
            chunk
        )
        is None
    )
    with np.load(folder / "features.npz") as data:
        assert (
            data["summary"].dtype == np.float32 and data["tokens"].dtype == np.float16
        )
        assert data["token_mask"].sum() == 25 and len(data["token_mask"]) == 750
        assert data["tokens"].shape == (2, 750, 2)
        assert np.all(data["tokens"][:, 25:] == 0)
        assert data["trajectory_mask"].sum() == 1 and len(data["trajectory"]) == 30
    (folder / "features.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        cache.get(chunk)
    other = dict(chunk, start_sample=1, chunk_id="other")
    cache.put(other, None, "insufficient_audio: near-silent waveform")
    assert cache.get(other)["status"] == "insufficient_audio"


def test_streamed_cache_equals_direct_features_and_resumes(tmp_path):
    sr = 24000
    audio = (0.1 * np.sin(np.arange(sr * 2) * 0.04)).astype(np.float32)
    path = tmp_path / "clip.wav"
    sf.write(path, audio, sr, subtype="FLOAT")

    class TinyEncoder:
        calls = 0

        def encode(self, x, sample_rate):
            self.calls += 1
            return {
                "summary": np.array([x.mean(), x.std()], dtype=np.float32),
                "tokens": np.ones((2, 50, 2), dtype=np.float32),
                "trajectory": np.ones((2, 4), dtype=np.float32),
                "trajectory_valid_duration_s": np.ones(2, dtype=np.float32),
                "gain": 1.0,
            }

    chunk = {
        "chunk_id": "test",
        "inventory_id": "fixture",
        "audio_path": "clip.wav",
        "file_checksum": file_hash(path),
        "start_sample": 0,
        "valid_samples": len(audio),
        "window_samples": sr * 30,
        "sample_rate": sr,
        "valid_duration_s": 2,
        "right_padding_samples": sr * 28,
        "total_samples": len(audio),
        "decode_identity": digest([file_hash(path), sr, decoder_version()]),
    }
    cfg = {"dataset_root": str(tmp_path), "sample_rate": sr, "stride_seconds": 15}
    cache = FeatureCache(tmp_path / "cache", {"frame_rate": 25}, 0, 1)
    encoder = TinyEncoder()
    first = extract([chunk], cfg, encoder, cache)
    second = extract([chunk], cfg, encoder, cache)
    assert encoder.calls == 1 and not first[0]["cache_hit"] and second[0]["cache_hit"]
    key = cache_identity(chunk, cache.protocol)
    with np.load(cache.root / key[:2] / key / "features.npz") as data:
        np.testing.assert_allclose(
            data["summary"], [audio.mean(), audio.std()], atol=1e-7
        )
