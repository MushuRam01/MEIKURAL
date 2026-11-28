import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import digest, file_hash, save_json, write_rows
from ragsense.evaluation.retrieval import classification_metrics, evaluate, uncertainty
from ragsense.features.cache import (
    EXTRACTION_SOURCES,
    FeatureCache,
    extraction_code_hashes,
)
from ragsense.features.catalog import Catalog
from ragsense.retrieval.index import ExactIndex, build_index, write_index
from ragsense.retrieval.query import aggregate, query_audio, search, search_many


def reference(i, label, parent=None, group=None):
    return {
        "inventory_id": f"asset{i}",
        "chronological_index": 0,
        "label_id": label,
        "label_name": label,
        "label_raw": label,
        "split": "train",
        "fit_eligible": True,
        "data_role": "learning_pool",
        "parent_recording_id": parent or f"p{i}",
        "evidence_group": group or f"g{i}",
        "split_group": "shared_musician_component",
        "file_checksum": f"hash{i}",
        "all_artist_ids": [f"artist{i}"],
        "artist": {"mbid": f"artist{i}", "name": f"Artist {i}"},
    }


def toy_index():
    refs = [
        reference(0, "A", "p0", "g0"),
        reference(1, "A", "p0", "g0"),
        reference(2, "B"),
        reference(3, "C"),
    ]
    vectors = np.array([[1, 0], [1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    return ExactIndex(
        vectors,
        refs,
        {
            "forbidden_labels": ["OOD"],
            "dimension": 2,
            "norm_tolerance": 1e-4,
            "experiment": "combined",
            "scope": "full",
            "build_identity": "fixture",
            "settings": {"default_k": 3},
        },
    )


def test_exact_ranking_diversity_self_exclusion_and_truth_independence():
    index = toy_index()
    q = np.array([1, 0], dtype=np.float32)
    result = search(index, q, {}, 5)
    assert [r["inventory_id"] for r in result["references"]] == [
        "asset0",
        "asset2",
        "asset3",
    ]
    assert (
        result["actual_k"] == 3
        and len({r["split_group"] for r in result["references"]}) == 1
    )
    assert result["references"][1]["cosine"] == pytest.approx(0.8)
    same = search(index, q, {"parent_recording_id": "p0"}, 5)
    assert [r["inventory_id"] for r in same["references"]] == ["asset2", "asset3"]
    assert search(index, q, {"label_id": "A"}) == search(index, q, {"label_id": "B"})
    batched = search_many(index, [q, q], [{}, {}], 3, 1)
    assert batched == [search(index, q, {}, 3)] * 2


@pytest.mark.parametrize(
    "change",
    [
        {"split": "validation"},
        {"fit_eligible": False},
        {"data_role": "evaluation_only"},
        {"label_raw": "OOD"},
    ],
)
def test_forbidden_reference_rows(change):
    index = toy_index()
    refs = copy.deepcopy(index.references)
    refs[0].update(change)
    with pytest.raises(ValueError):
        ExactIndex(index.vectors, refs, index.manifest)


def test_invalid_vectors_and_no_candidate():
    index = toy_index()
    for q in [np.zeros(2), np.array([np.nan, 0]), np.ones(3), np.array([2, 0])]:
        with pytest.raises(ValueError):
            search(index, q, {})
    one = ExactIndex(index.vectors[:1], index.references[:1], index.manifest)
    assert (
        search(one, np.array([1, 0]), {"file_checksum": "hash0"})["status"]
        == "no_references"
    )
    with pytest.raises(ValueError):
        search(index, np.array([1, 0]), {}, 0)


def test_index_reload_and_corruption(tmp_path):
    old = toy_index()
    path = tmp_path / "index"
    new = write_index(path, old.vectors, old.references, old.manifest)
    assert search(old, np.array([1, 0]), {}) == search(new, np.array([1, 0]), {})
    (path / "references.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        ExactIndex.load(path)


def test_scoped_protocol_ignores_unrelated_modules(tmp_path):
    base = tmp_path / "AI_system/src/ragsense"
    for name in EXTRACTION_SOURCES:
        p = base / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("source")
    before = extraction_code_hashes(tmp_path)
    (base / "retrieval").mkdir()
    (base / "retrieval/unrelated.py").write_text("new logic")
    assert extraction_code_hashes(tmp_path) == before
    (base / "audio/stream.py").write_text("changed decoder")
    assert extraction_code_hashes(tmp_path) != before


def test_duration_metrics_and_unavailable_bootstrap():
    rows = [
        {"valid_duration_s": 20, "ranking": [{"concept_id": "A", "support": 1}]},
        {"valid_duration_s": 10, "ranking": [{"concept_id": "B", "support": 1}]},
        {"valid_duration_s": 30, "ranking": []},
    ]
    result = aggregate(rows, {"A": "A", "B": "B"})
    assert (
        result["ranking"][0]["support"] == pytest.approx(2 / 3)
        and result["failed_windows"] == 1
    )
    assert aggregate([rows[-1]], {})["status"] == "no_prediction"
    units = [{"truth": "A", "ranking": []}]
    assert classification_metrics(units)["accuracy"] == 0
    assert (
        uncertainty(units, {"minimum_bootstrap_groups": 5, "bootstrap_samples": 10})[
            "status"
        ]
        == "unavailable_insufficient_groups"
    )


def fixture_catalog(tmp_path):
    output = tmp_path / "stage"
    output.mkdir()
    encoder = {
        "selected_layers_one_based": [1],
        "expected_hidden_size": 1,
        "sample_rate": 24000,
    }
    ep = tmp_path / "encoder.json"
    save_json(ep, encoder)
    cfg = {
        "output_root": str(output),
        "encoder_config": str(ep),
        "dataset_root": str(tmp_path),
        "sample_rate": 24000,
        "stride_seconds": 15,
        "window_seconds": 30,
        "ood_validation_labels": ["OV"],
        "ood_test_labels": ["OT"],
        "cache_min_free_gib": 0,
        "cache_max_gib": 1,
    }
    cp = tmp_path / "pipeline.json"
    save_json(cp, cfg)
    records = []
    chunks = []
    for i, (split, label, z) in enumerate(
        [
            ("train", "A", [1, 0]),
            ("train", "B", [0, 1]),
            ("validation", "A", [1, 0]),
            ("test", "B", [0, 1]),
        ]
    ):
        records.append(
            {
                "inventory_id": f"a{i}",
                "file_checksum": f"h{i}",
                "primary_split": split,
                "combined_split": split,
                "primary_fit_eligible": split == "train",
                "combined_fit_eligible": split == "train",
                "final_label": {
                    "concept_id": label,
                    "name_canonical": label,
                    "name_raw": label,
                },
                "primary_evaluation_scope": "known",
                "combined_evaluation_scope": "known",
                "data_role": "evaluation_only" if split == "test" else "learning_pool",
                "source_dataset": "fixture",
                "source_split": None,
                "parent_recording_id": f"p{i}",
                "leakage_group": f"g{i}",
                "split_group": f"s{i}",
                "principal_artist": {"mbid": f"artist{i}", "name": f"Artist {i}"},
                "all_artists": [{"mbid": f"artist{i}"}],
            }
        )
        chunks.append(
            {
                "inventory_id": f"a{i}",
                "chunk_id": f"c{i}",
                "chronological_index": 0,
                "file_checksum": f"h{i}",
                "primary_split": split,
                "combined_split": split,
                "start_sample": 0,
                "valid_samples": 24000,
                "window_samples": 720000,
                "sample_rate": 24000,
                "valid_duration_s": 1,
                "right_padding_samples": 696000,
                "audio_path": f"a{i}.wav",
                "start_s": 0,
                "end_s": 1,
            }
        )
    write_rows(output / "recordings.jsonl", records)
    write_rows(output / "chunks.jsonl", chunks)
    identity = {"fixture": True}
    save_json(output / "identity.json", identity)
    report = {
        "config_hash": digest(cfg),
        "chunk_index_sha256": file_hash(output / "chunks.jsonl"),
        "recordings_sha256": file_hash(output / "recordings.jsonl"),
    }
    save_json(output / "report.json", report)
    save_json(
        output / "COMPLETE",
        {
            "identity": digest(identity),
            "report_sha256": file_hash(output / "report.json"),
        },
    )
    protocol = {
        "encoder_config": encoder,
        "frame_rate": 25,
        "code": {},
        "decoder": "fixture",
        "versions": {},
    }
    cache = FeatureCache(output / "features" / digest(protocol), protocol, 0, 1)
    save_json(cache.root / "protocol.json", protocol)
    for chunk, z in zip(chunks, [[1, 0], [0, 1], [1, 0], [0, 1]], strict=True):
        cache.put(
            chunk,
            {
                "summary": np.array(z, dtype=np.float32),
                "tokens": np.ones((1, 25, 1), dtype=np.float32),
                "trajectory": np.ones((1, 1), dtype=np.float32),
                "trajectory_valid_duration_s": np.ones(1, dtype=np.float32),
                "gain": 1,
            },
        )
    settings = {
        "pipeline_config": str(cp),
        "output_root": str(tmp_path / "retrieval"),
        "feature_protocol": digest(protocol),
        "k_candidates": [1, 3],
        "default_k": 1,
        "norm_tolerance": 1e-4,
        "query_batch_size": 2,
        "bootstrap_samples": 0,
        "minimum_bootstrap_groups": 5,
        "seed": 42,
    }
    return settings, cache, chunks


def test_catalog_index_validation_freeze_and_final_gates(tmp_path):
    settings, cache, chunks = fixture_catalog(tmp_path)
    index, _path = build_index(settings, "primary")
    assert len(index.references) == 2 and all(
        r["split"] == "train" for r in index.references
    )
    report, target = evaluate(settings, "primary", "validation", freeze=True)
    assert report["results"]["1"]["metrics"]["accuracy"] == 1
    frozen_hash = file_hash(target)
    with pytest.raises(ValueError, match="already frozen"):
        evaluate(settings, "primary", "validation")
    assert file_hash(target) == frozen_hash
    with pytest.raises(ValueError, match="requires --final"):
        evaluate(settings, "primary", "test")
    final, _ = evaluate(settings, "primary", "test", final=True)
    assert final["results"]["1"]["metrics"]["accuracy"] == 1
    with pytest.raises(ValueError, match="Final report exists"):
        evaluate(settings, "primary", "test", final=True)
    bad = dict(settings, feature_protocol="0" * 64)
    with pytest.raises(FileNotFoundError):
        Catalog(bad)
    # A requested missing entry is an error rather than silently dropping a query.
    from ragsense.features.cache import cache_identity

    key = cache_identity(chunks[2], cache.protocol)
    (cache.root / key[:2] / key / "status.json").unlink()
    with pytest.raises(ValueError, match="Missing requested"):
        Catalog(settings).read(chunks[2])


def test_shared_content_keeps_distinct_asset_receipts(tmp_path):
    _settings, cache, chunks = fixture_catalog(tmp_path)
    first = chunks[0]
    second = dict(first, inventory_id="alternate-asset")
    cache.record(first, cache.get(first), True)
    cache.record(second, cache.get(second), True)
    receipts = [
        json.loads(p.read_text()) for p in (cache.root / "receipts").glob("*.json")
    ]
    assert {r["inventory_id"] for r in receipts} == {
        first["inventory_id"],
        second["inventory_id"],
    }
    assert len({r["cache_key"] for r in receipts}) == 1


def test_raw_and_direct_query_agree_without_labels_or_tonic(tmp_path):
    index = toy_index()
    index.manifest.update(
        encoder_config={"sample_rate": 24000, "minimum_samples": 1025},
        pipeline_settings={
            "window_seconds": 30,
            "stride_seconds": 15,
            "output_root": str(tmp_path / "missing"),
        },
        extraction_code={},
        feature_protocol="fixture",
    )
    path = tmp_path / "audio.wav"
    audio = (0.1 * np.sin(np.arange(24000) * 0.04)).astype(np.float32)
    sf.write(path, audio, 24000, subtype="FLOAT")

    class Encoder:
        device = "cpu"

        def encode(self, x, sr):
            return {"summary": np.array([1, 0], dtype=np.float32)}

    result = query_audio(path, index, 1, Encoder())
    assert (
        result["windows"][0]["references"]
        == search(index, np.array([1, 0]), {"file_checksum": file_hash(path)}, 1)[
            "references"
        ]
    )
    assert result["ground_truth_or_annotation_tonic_used"] is False
