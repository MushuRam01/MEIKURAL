import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.audio.stream import decoder_version
from ragsense.common import digest, file_hash, save_json
from ragsense.evaluation.handpicked import (
    encode_selection,
    external_chunks,
    external_confusion,
    inverted,
    performance_plot,
    tile_matches,
)
from ragsense.features.cache import FeatureCache
from ragsense.features.catalog import Catalog
from ragsense.retrieval.index import build_index
from test_retrieval import fixture_catalog


def test_protection_excludes_reference_and_updates_scope(tmp_path):
    settings, _cache, _chunks = fixture_catalog(tmp_path)
    report = json.loads((tmp_path / "stage/report.json").read_text())
    overlay = tmp_path / "protection.json"
    save_json(
        overlay,
        {
            "stage_recordings_sha256": report["recordings_sha256"],
            "excluded_evidence_groups": ["g0"],
        },
    )
    settings["protection"] = {"path": str(overlay), "sha256": file_hash(overlay)}
    catalog = Catalog(settings)
    assert not catalog.allowed(catalog.records["a0"])
    assert catalog.records["a2"]["primary_evaluation_scope"] == "unseen"
    index, _ = build_index(settings, "primary")
    assert [r["inventory_id"] for r in index.references] == ["a1"]
    overlay.write_text("{}")
    with pytest.raises(ValueError, match="manifest changed"):
        Catalog(settings)


def test_principal_artist_is_used_when_expanded_credits_are_empty(tmp_path):
    from ragsense.retrieval.query import search

    settings, _cache, chunks = fixture_catalog(tmp_path)
    index, _ = build_index(settings, "primary")
    catalog = Catalog(settings)
    catalog.records["a2"]["all_artists"] = []
    catalog.records["a2"]["principal_artist"] = {"mbid": "artist0"}
    query = catalog.reference(chunks[2], {"cache_key": "fixture"}, "primary")
    assert query["all_artist_ids"] == ["artist0"]
    with pytest.raises(ValueError, match="leakage"):
        search(index, np.array([1, 0], dtype=np.float32), query)


def test_tiles_match_subsections_of_long_audio_fingerprint():
    sys.path.insert(0, str(ROOT / "AI_system/audit_misc_tmp_scripts"))
    from merge_sources import find_subclip

    rng = np.random.default_rng(4)
    reference = rng.integers(0, 2**32, 3000, dtype=np.uint32)
    query = rng.integers(0, 2**32, 2000, dtype=np.uint32)
    query[600:1200] = reference[1800:2400]
    cfg = json.loads((ROOT / "AI_system/configs/merge_sources.json").read_text())
    matches = tile_matches(
        query, [reference], inverted([reference]), cfg, 256, 128, find_subclip
    )
    assert len(matches) == 1 and matches[0]["tiles"] >= 2
    assert matches[0]["minimum_bit_error"] == 0


def test_async_writer_resumes_without_reencoding(tmp_path):
    sr = 24000
    path = tmp_path / "a.wav"
    sf.write(path, np.sin(np.arange(sr) * 0.03) * 0.1, sr, subtype="FLOAT")
    row = {
        "inventory_id": "external",
        "chronological_index": 0,
        "chunk_id": "c",
        "file_checksum": file_hash(path),
        "start_sample": 0,
        "valid_samples": sr,
        "window_samples": 30 * sr,
        "right_padding_samples": 29 * sr,
        "sample_rate": sr,
        "valid_duration_s": 1,
        "total_samples": sr,
        "audio_path": "a.wav",
        "decode_identity": digest([file_hash(path), sr, decoder_version()]),
    }

    class Encoder:
        calls = 0

        def encode(self, audio, sample_rate):
            self.calls += 1
            return {
                "summary": np.array([1, 0], dtype=np.float32),
                "tokens": np.ones((1, 25, 1), dtype=np.float32),
                "trajectory": np.ones((1, 1), dtype=np.float32),
                "trajectory_valid_duration_s": np.ones(1, dtype=np.float32),
                "gain": 1,
            }

    encoder = Encoder()
    cache = FeatureCache(tmp_path / "cache", {"frame_rate": 25}, 0, 1)
    pipeline = {"dataset_root": str(tmp_path), "sample_rate": sr, "stride_seconds": 15}
    assert not encode_selection([row], pipeline, encoder, cache, 2)[0]["cache_hit"]
    assert encode_selection([row], pipeline, encoder, cache, 2)[0]["cache_hit"]
    assert encoder.calls == 1


def test_external_chunk_metadata_and_plots(tmp_path):
    from types import SimpleNamespace

    asset = {
        "inventory_id": "external",
        "file_checksum": "checksum",
        "relative_path": "raag/a.mp3",
        "total_samples": 31 * 24000,
        "decode_identity": "decoder",
        "truth": "a",
        "truth_name": "A",
    }
    rows = external_chunks(
        [asset], {"sample_rate": 24000, "window_seconds": 30, "stride_seconds": 15}
    )
    assert [(r["start_s"], r["valid_duration_s"]) for r in rows] == [(0, 30), (15, 16)]
    assert all("truth" not in r for r in rows)
    ranking = [{"concept_id": "b", "name": "B", "support": 1.0}]
    for row in rows:
        row["ranking"] = ranking
        row["status"] = "retrieval_only"
    result = dict(
        asset,
        ranking=ranking,
        usable_windows=2,
        failed_windows=0,
        truth_rank=None,
        windows=rows,
    )
    index = SimpleNamespace(labels={"a": "A", "b": "B"})
    performance_plot(tmp_path / "performance.png", asset, rows, result, index)
    external_confusion(tmp_path, [result], index)
    assert (tmp_path / "performance.png").stat().st_size > 1000
    assert (tmp_path / "confusion_songs.png").stat().st_size > 1000
    assert "raag/a.mp3,A,B" in (tmp_path / "song_predictions.csv").read_text()
    assert "retrieval_only,0.0,1.0" in (tmp_path / "window_scores.csv").read_text()
