"""Bounded real-data integration check; no bulk extraction or final-test access."""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import digest, load_config, read_rows, save_json
from ragsense.encoders.mert import FrozenMERT
from ragsense.evaluation.retrieval import evaluate
from ragsense.features.cache import FeatureCache, extract, make_protocol
from ragsense.features.catalog import Catalog, load_settings
from ragsense.retrieval.index import ExactIndex, build_index
from ragsense.retrieval.query import query_audio, search


def main():
    cfg = load_config()
    output = ROOT / cfg["output_root"]
    records = read_rows(output / "recordings.jsonl")
    chunks = read_rows(output / "chunks.jsonl")
    query = next(
        r
        for r in records
        if r["primary_split"] == "validation"
        and r["primary_evaluation_scope"] == "known"
    )
    eligible = [r for r in records if r["primary_fit_eligible"]]
    same = next(
        r
        for r in eligible
        if r["final_label"]["concept_id"] == query["final_label"]["concept_id"]
    )
    refs = [same] + [r for r in eligible if r["inventory_id"] != same["inventory_id"]][
        :2
    ]
    short = next(
        r
        for r in records
        if r["combined_fit_eligible"]
        and r["source_dataset"] != "saraga_hindustani_1.5"
        and r["duration_seconds"] < 25
    )
    asset_ids = {r["inventory_id"] for r in refs + [query, short]}
    chosen = [
        c
        for c in chunks
        if c["inventory_id"] in asset_ids and c["chronological_index"] == 0
    ]
    protocol = make_protocol(cfg)
    pid = digest(protocol)
    cache = FeatureCache(
        output / "features" / pid,
        protocol,
        cfg["cache_min_free_gib"],
        cfg["cache_max_gib"],
    )
    save_json(cache.root / "protocol.json", protocol)
    # This single-process check shares the same writer protection as bulk extraction.
    import os

    lock = cache.root / ".writer.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        encoder = FrozenMERT(ROOT / cfg["encoder_config"])
        started = time.perf_counter()
        first = extract(chosen, cfg, encoder, cache)
        resumed = extract(chosen, cfg, None, cache)
        assert len(first) == 5 and all(r["cache_hit"] for r in resumed)
    finally:
        lock.unlink(missing_ok=True)
    settings = load_settings()
    settings["feature_protocol"] = pid
    # Pin the selected protocol explicitly for subsequent user-launched full commands.
    save_json(ROOT / "AI_system/configs/retrieval.json", settings)
    smoke = dict(
        settings, output_root=f"AI_system/artifacts/retrieval/smoke_{pid[:12]}"
    )
    smoke_root = ROOT / smoke["output_root"]
    save_json(smoke_root / "config.json", smoke)
    ref_keys = {(r["inventory_id"], 0) for r in refs}
    query_keys = {(query["inventory_id"], 0)}
    _index, index_path = build_index(smoke, "primary", ref_keys)
    loaded = ExactIndex.load(index_path)
    catalog = Catalog(smoke)
    raw_path = ROOT / cfg["dataset_root"] / short["view_audio_path"]
    raw = query_audio(raw_path, loaded, smoke["default_k"], encoder)
    short_chunk = next(c for c in chosen if c["inventory_id"] == short["inventory_id"])
    vector, info = catalog.read(short_chunk)
    meta = catalog.reference(short_chunk, info, "primary")
    direct = search(loaded, vector, meta, smoke["default_k"])
    assert [r["inventory_id"] for r in raw["windows"][0]["references"]] == [
        r["inventory_id"] for r in direct["references"]
    ]
    np.testing.assert_allclose(
        [r["cosine"] for r in raw["windows"][0]["references"]],
        [r["cosine"] for r in direct["references"]],
        atol=1e-5,
    )
    evaluation, evaluation_path = evaluate(
        smoke, "primary", "validation", selected_keys=query_keys
    )
    assert evaluation["scope"] == "smoke"
    save_json(smoke_root / "raw_query.json", raw)
    report = {
        "scope": "bounded_mechanics_smoke_not_accuracy_evaluation",
        "selected_cache_windows": 5,
        "resume_hits": sum(r["cache_hit"] for r in resumed),
        "device": encoder.device,
        "indexed_reference_windows": len(loaded.references),
        "indexed_parent_groups": len({r["evidence_group"] for r in loaded.references}),
        "validation_query_windows": 1,
        "raw_cached_reference_and_cosine_agreement": True,
        "feature_protocol": pid,
        "cache_root": str(cache.root),
        "index_path": str(index_path),
        "evaluation_path": str(evaluation_path),
        "seconds_excluding_model_startup": time.perf_counter() - started,
        "no_final_test_or_bulk_extraction": True,
        "no_calibration_or_musicological_accuracy_claim": True,
    }
    save_json(smoke_root / "verification.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
