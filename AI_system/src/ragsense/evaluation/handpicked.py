"""Audited external validation and protected development extraction orchestration."""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ragsense.audio.stream import count_samples, decoder_version, window_bounds, windows
from ragsense.common import (
    ROOT,
    digest,
    file_hash,
    load_config,
    save_json,
    write_rows,
)
from ragsense.features.catalog import Catalog, load_settings, load_stage

_REFERENCES = []
_INVERTED = {}
_MATCH_CFG = {}
_TILE = 256
_STRIDE = 128
_FIND = None


def settings(path=None):
    return json.loads(
        Path(path or ROOT / "AI_system/configs/handpicked.json").read_text()
    )


def audit_helpers():
    sys.path.insert(0, str(ROOT / "AI_system/audit_misc_tmp_scripts"))
    from audit_saraga import inspect_media
    from merge_sources import find_subclip

    return inspect_media, find_subclip


def inverted(references):
    lookup = defaultdict(list)
    for i, values in enumerate(references):
        for position, value in enumerate(values):
            for shift in (0, 8, 16):
                lookup[(shift, (int(value) >> shift) & 65535)].append((i, position))
    return lookup


def tile_matches(values, references, lookup, cfg, tile, stride, find):
    if len(values) < cfg["fingerprint_minimum_frames"]:
        return []
    starts = sorted(
        set(
            list(range(0, max(1, len(values) - tile + 1), stride))
            + [max(0, len(values) - tile)]
        )
    )
    matches = defaultdict(list)
    for start in starts:
        for hit in find(values[start : start + tile], references, lookup, cfg):
            matches[hit["reference_index"]].append(
                dict(
                    hit,
                    source_tile_start=start,
                    external_minus_source_frames=hit["reference_offset_frames"] - start,
                )
            )
    return [
        {
            "reference_index": i,
            "tiles": len(hits),
            "minimum_bit_error": min(h["bit_error"] for h in hits),
            "examples": sorted(hits, key=lambda h: h["bit_error"])[:4],
        }
        for i, hits in matches.items()
    ]


def match_source(row):
    fp = row.get("audio_fingerprint")
    if not fp:
        return []
    path = ROOT / fp["path"]
    if file_hash(path) != fp["sha256"]:
        raise ValueError("Source fingerprint checksum changed")
    values = np.fromfile(path, dtype="<u4")
    hits = tile_matches(
        values, _REFERENCES, _INVERTED, _MATCH_CFG, _TILE, _STRIDE, _FIND
    )
    return [
        dict(
            source_asset=row["inventory_id"],
            source_evidence_group=row["leakage_group"],
            **h,
        )
        for h in hits
    ]


def external_files(cfg):
    root = ROOT / cfg["root"]
    extensions = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".mp4"}
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions
    )
    if not files:
        raise ValueError("No handpicked audio files")
    rows = []
    for p in files:
        relative = p.relative_to(root)
        if len(relative.parts) < 2 or relative.parts[0] not in cfg["label_mapping"]:
            raise ValueError(f"Unknown/unlabelled external folder: {relative}")
        checksum = file_hash(p)
        rows.append(
            {
                "inventory_id": "external-"
                + digest([relative.as_posix(), checksum])[:24],
                "source_path": str(p),
                "relative_path": relative.as_posix(),
                "folder_label": relative.parts[0],
                "file_checksum": checksum,
                "bytes": p.stat().st_size,
                "data_role": "evaluation_only",
                "label_source": "user_provided_folder_whole_performance",
                "decode_ok": False,
                "notes": [],
            }
        )
    return rows


def audit(cfg):
    global _REFERENCES, _INVERTED, _MATCH_CFG, _TILE, _STRIDE, _FIND
    base = load_settings(ROOT / cfg["retrieval_base"])
    pipeline = load_config(ROOT / base["pipeline_config"])
    _, stage_report, records, _ = load_stage(pipeline)
    out = ROOT / cfg["output_root"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "fingerprints").mkdir(exist_ok=True)
    files = external_files(cfg)
    manifest = out / "protection.json"
    listing = digest([(r["relative_path"], r["file_checksum"]) for r in files])
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if (
            old["configuration_sha256"] != digest(cfg)
            or old["external_listing_sha256"] != listing
        ):
            raise ValueError("Frozen external audit changed; select a new version")
        print("Verified existing external audit identity", flush=True)
        return old
    inspect_media, _FIND = audit_helpers()
    media = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    match_cfg = json.loads((ROOT / "AI_system/configs/merge_sources.json").read_text())
    known = {
        r["final_label"]["name_canonical"]: r["final_label"]["concept_id"]
        for r in records.values()
        if r["final_label"]
    }

    def inspect(row):
        label = cfg["label_mapping"][row["folder_label"]]
        if label not in known:
            raise ValueError("Unknown canonical handpicked label")
        row.update(truth=known[label], truth_name=label)
        row = inspect_media(Path(row["source_path"]), out, media, row)
        if not row["decode_ok"]:
            raise RuntimeError(f"External decode failed: {row}")
        row["total_samples"] = count_samples(
            row["source_path"], pipeline["sample_rate"]
        )
        row["decode_identity"] = digest(
            [row["file_checksum"], pipeline["sample_rate"], decoder_version()]
        )
        return row

    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        assets = []
        for i, r in enumerate(pool.map(inspect, files), 1):
            assets.append(r)
            print(
                f"External decoded/indexed {i}/{len(files)} {r['relative_path']}",
                flush=True,
            )
    _REFERENCES = [
        np.fromfile(r["audio_fingerprint"]["path"], dtype="<u4") for r in assets
    ]
    _INVERTED = inverted(_REFERENCES)
    _MATCH_CFG = match_cfg
    _TILE = cfg["fingerprint_segment_frames"]
    _STRIDE = cfg["fingerprint_stride_frames"]
    links = []
    with mp.get_context("fork").Pool(cfg["workers"]) as pool:
        for i, hits in enumerate(
            pool.imap(match_source, records.values(), chunksize=4), 1
        ):
            links.extend(
                dict(h, external_asset=assets[h["reference_index"]]["inventory_id"])
                for h in hits
            )
            if i % 100 == 0:
                print(
                    f"Cross-source fingerprint audit {i}/{len(records)} candidate pairs={len(links)}",
                    flush=True,
                )
    # External/external comparisons: longer references first, never compare with self.
    earlier = []
    earlier_rows = []
    lookup = {}
    external_links = []
    for row in sorted(assets, key=lambda r: -r["duration_seconds"]):
        values = np.fromfile(row["audio_fingerprint"]["path"], dtype="<u4")
        for h in tile_matches(
            values, earlier, lookup, match_cfg, _TILE, _STRIDE, _FIND
        ):
            external_links.append(
                dict(
                    a=row["inventory_id"],
                    b=earlier_rows[h["reference_index"]]["inventory_id"],
                    **h,
                )
            )
        earlier.append(values)
        earlier_rows.append(row)
        lookup = inverted(earlier)
    parent = {r["inventory_id"]: r["inventory_id"] for r in assets}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for link in external_links:
        a, b = find(link["a"]), find(link["b"])
        parent[max(a, b)] = min(a, b)
    checksums = {}
    for row in assets:
        if row["file_checksum"] in checksums:
            a, b = find(row["inventory_id"]), find(checksums[row["file_checksum"]])
            parent[max(a, b)] = min(a, b)
        checksums[row["file_checksum"]] = row["inventory_id"]
        for source in records.values():
            if source["file_checksum"] == row["file_checksum"] or source.get(
                "decoded_pcm_sha256"
            ) == row.get("decoded_pcm_sha256"):
                links.append(
                    {
                        "source_asset": source["inventory_id"],
                        "source_evidence_group": source["leakage_group"],
                        "external_asset": row["inventory_id"],
                        "method": "exact_hash",
                    }
                )
    labels = defaultdict(set)
    for row in assets:
        row["evidence_group"] = find(row["inventory_id"])
        labels[row["evidence_group"]].add(row["truth"])
    if any(len(v) > 1 for v in labels.values()):
        raise ValueError(
            "Fingerprint-linked external labels conflict; review before fitting"
        )
    excluded = sorted({r["source_evidence_group"] for r in links})
    for experiment in ["primary", "combined"]:
        supported = {
            r["final_label"]["concept_id"]
            for r in records.values()
            if r[experiment + "_fit_eligible"] and r["leakage_group"] not in excluded
        }
        if not {r["truth"] for r in assets} <= supported:
            raise ValueError(
                "Overlap exclusions removed required known-label reference support"
            )
    result = {
        "version": cfg["version"],
        "configuration_sha256": digest(cfg),
        "external_listing_sha256": listing,
        "stage_recordings_sha256": stage_report["recordings_sha256"],
        "assets": assets,
        "excluded_evidence_groups": excluded,
        "cross_source_candidate_pairs": links,
        "external_candidate_pairs": external_links,
        "policy": "All fingerprint candidates conservatively quarantined; matches are not asserted confirmed duplicates",
        "limitation": "Tiled bounded Chromaprint screen can miss time/pitch modifications or weak/short matches; unknown artists remain unresolved",
    }
    save_json(manifest, result)
    run = dict(
        base,
        version="retrieval_" + cfg["version"],
        output_root="AI_system/artifacts/retrieval/retrieval_" + cfg["version"],
        protection={
            "path": str(manifest.relative_to(ROOT)),
            "sha256": file_hash(manifest),
        },
    )
    save_json(ROOT / cfg["retrieval_run_config"], run)
    print(
        json.dumps(
            {
                "external_assets": len(assets),
                "excluded_groups": len(excluded),
                "candidate_pairs": len(links),
                "external_pairs": len(external_links),
            },
            indent=2,
        )
    )
    return result


def require_gpu(cfg):
    import torch

    if cfg["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for approved full encoding run")
    torch.set_num_threads(8)


def protected_config(cfg):
    settings = load_settings(ROOT / cfg["retrieval_run_config"])
    catalog = Catalog(settings)
    protection = json.loads((ROOT / settings["protection"]["path"]).read_text())
    if protection["configuration_sha256"] != digest(cfg):
        raise ValueError("Handpicked configuration changed since frozen audit")
    if external_files_identity(cfg) != protection["external_listing_sha256"]:
        raise ValueError("External files changed since frozen audit")
    return settings, catalog, protection


def external_files_identity(cfg):
    return digest(
        [(r["relative_path"], r["file_checksum"]) for r in external_files(cfg)]
    )


def encode_selection(chunks, pipeline, encoder, cache, pending_limit=3):
    """Single GPU producer overlaps a single serial compression writer, bounded RAM."""
    groups = defaultdict(list)
    for row in chunks:
        groups[row["inventory_id"]].append(row)
    pending = deque()
    results = []
    started = time.perf_counter()

    def store(row, features, reason):
        return cache.record(row, cache.put(row, features, reason), False)

    with ThreadPoolExecutor(max_workers=1) as writer:
        for rows in groups.values():
            missing = {}
            for row in rows:
                info = cache.get(row, validate_arrays=False)
                if info:
                    results.append(cache.record(row, info, True))
                else:
                    missing[row["start_sample"]] = row
            if not missing:
                continue
            first = rows[0]
            path = ROOT / pipeline["dataset_root"] / first["audio_path"]
            if file_hash(path) != first["file_checksum"]:
                raise ValueError("Audio changed since index")
            if first["decode_identity"] != digest(
                [first["file_checksum"], pipeline["sample_rate"], decoder_version()]
            ):
                raise ValueError("Decoder changed")
            stream = windows(
                path,
                pipeline["sample_rate"],
                first["total_samples"],
                first["window_samples"],
                round(pipeline["stride_seconds"] * pipeline["sample_rate"]),
            )
            try:
                for start, audio in stream:
                    if start not in missing:
                        continue
                    row = missing.pop(start)
                    features = None
                    reason = None
                    try:
                        features = encoder.encode(audio, pipeline["sample_rate"])
                    except ValueError as e:
                        if not str(e).startswith("insufficient_audio:"):
                            raise
                        reason = str(e)
                    pending.append(writer.submit(store, row, features, reason))
                    if len(pending) >= pending_limit:
                        results.append(pending.popleft().result())
                    if len(results) % 50 == 0:
                        print(
                            f"Encoded/reused {len(results)}/{len(chunks)}; elapsed {time.perf_counter() - started:.1f}s",
                            flush=True,
                        )
                    if not missing:
                        break
            finally:
                stream.close()
            if missing:
                raise ValueError("Missing audio windows")
        while pending:
            results.append(pending.popleft().result())
    if len(results) != len(chunks):
        raise ValueError("Selection coverage incomplete")
    return results


def extract_development(cfg):
    from ragsense.encoders.mert import FrozenMERT
    from ragsense.features.cache import FeatureCache, make_protocol

    require_gpu(cfg)
    run, catalog, _ = protected_config(cfg)
    pipeline = catalog.pipeline
    protocol = make_protocol(pipeline)
    if digest(protocol) != run["feature_protocol"]:
        raise ValueError("Extraction protocol drift")
    selected = [
        c
        for c in catalog.chunks
        if c["combined_split"] in {"train", "validation"}
        and catalog.allowed(catalog.records[c["inventory_id"]])
    ]
    cache = FeatureCache(
        catalog.cache_root,
        protocol,
        pipeline["cache_min_free_gib"],
        pipeline["cache_max_gib"],
    )
    lock = cache.root / ".writer.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    report_path = ROOT / cfg["output_root"] / "development_extraction.json"
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if previous.get("status") == "complete" and previous.get("selected") == len(
            selected
        ):
            lock.unlink()
            print("Completed extraction exists; checking cache on resume", flush=True)
            for c in selected:
                if cache.get(c, validate_arrays=False) is None:
                    raise ValueError("Completed extraction lost a feature")
            return previous
    started = time.perf_counter()
    report = {
        "status": "running",
        "selected": len(selected),
        "protocol": digest(protocol),
        "protection": run["protection"],
    }
    save_json(report_path, report)
    try:
        import torch

        encoder = FrozenMERT(ROOT / pipeline["encoder_config"])
        torch.cuda.reset_peak_memory_stats()
        # Representative first windows of multiple source assets, cached as normal.
        firsts = [c for c in selected if c["chronological_index"] == 0]
        saraga = [
            c
            for c in firsts
            if catalog.records[c["inventory_id"]]["source_dataset"]
            == "saraga_hindustani_1.5"
        ]
        other = [
            c
            for c in firsts
            if catalog.records[c["inventory_id"]]["source_dataset"]
            != "saraga_hindustani_1.5"
        ]
        benchmark = (
            saraga[: cfg["benchmark_windows"] // 2]
            + other[: cfg["benchmark_windows"] // 2]
        )
        t = time.perf_counter()
        sample = encode_selection(
            benchmark, pipeline, encoder, cache, cfg["write_queue"]
        )
        save_json(
            ROOT / cfg["output_root"] / "benchmark.json",
            {
                "windows": len(sample),
                "seconds": time.perf_counter() - t,
                "device": encoder.device,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                "note": "Representative bounded measurement; full runtime includes resume/hashing/IO",
            },
        )
        results = encode_selection(
            selected, pipeline, encoder, cache, cfg["write_queue"]
        )
        report.update(
            status="complete",
            seconds=time.perf_counter() - started,
            failures=sum(r["status"] != "ok" for r in results),
            cache_hits=sum(r["cache_hit"] for r in results),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        write_rows(ROOT / cfg["output_root"] / "development_coverage.jsonl", results)
        save_json(report_path, report)
    except Exception as e:
        report.update(
            status="failed", error=str(e), seconds=time.perf_counter() - started
        )
        save_json(report_path, report)
        raise
    finally:
        lock.unlink(missing_ok=True)
    return report


def frozen_index(run, experiment):
    from ragsense.retrieval.index import ExactIndex

    base = ROOT / run["output_root"] / experiment
    index = ExactIndex.load(base / "index")
    choice = json.loads((base / "selection.json").read_text())
    if (
        index.manifest["scope"] != "full"
        or choice["index_identity"] != index.manifest["build_identity"]
        or choice["settings_hash"] != digest(run)
    ):
        raise ValueError("External evaluation requires frozen full index/settings")
    code = digest(
        {
            "query": file_hash(ROOT / "AI_system/src/ragsense/retrieval/query.py"),
            "evaluation": file_hash(
                ROOT / "AI_system/src/ragsense/evaluation/retrieval.py"
            ),
        }
    )
    if (
        code != choice["code_identity"]
        or file_hash(base / "validation_report.json")
        != choice["validation_report_sha256"]
    ):
        raise ValueError("Frozen validation/scoring identity changed")
    excluded = set(
        json.loads((ROOT / run["protection"]["path"]).read_text())[
            "excluded_evidence_groups"
        ]
    )
    if any(r["evidence_group"] in excluded for r in index.references):
        raise ValueError("External-related reference in index")
    return index, choice


def external_chunks(assets, pipeline):
    sr = pipeline["sample_rate"]
    window = round(sr * pipeline["window_seconds"])
    stride = round(sr * pipeline["stride_seconds"])
    rows = []
    for asset in assets:
        for i, (start, valid) in enumerate(
            window_bounds(asset["total_samples"], window, stride)
        ):
            rows.append(
                {
                    "inventory_id": asset["inventory_id"],
                    "chronological_index": i,
                    "chunk_id": digest([asset["file_checksum"], start, valid, sr]),
                    "file_checksum": asset["file_checksum"],
                    "audio_path": asset["relative_path"],
                    "start_sample": start,
                    "valid_samples": valid,
                    "window_samples": window,
                    "total_samples": asset["total_samples"],
                    "sample_rate": sr,
                    "right_padding_samples": window - valid,
                    "valid_duration_s": valid / sr,
                    "start_s": start / sr,
                    "end_s": (start + valid) / sr,
                    "decode_identity": asset["decode_identity"],
                }
            )
    return rows


def performance_plot(path, asset, rows, result, index):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    candidates = [r["concept_id"] for r in result["ranking"][:5]]
    if asset["truth"] not in candidates:
        candidates.append(asset["truth"])
    fig, (timeline, bars) = plt.subplots(
        1,
        2,
        figsize=(17, 7),
        gridspec_kw={"width_ratios": [2, 1]},
        layout="constrained",
    )
    times = [(r["start_s"] + r["end_s"]) / 120 for r in rows]
    for label in candidates:
        values = [
            next((c["support"] for c in w["ranking"] if c["concept_id"] == label), 0.0)
            if w["ranking"]
            else np.nan
            for w in rows
        ]
        timeline.plot(
            times,
            values,
            label=index.labels.get(label, asset["truth_name"]),
            linewidth=1.3,
        )
    timeline.set(
        xlabel="Input time (minutes)",
        ylabel="Comparative neighbour vote support",
        ylim=(-0.02, 1.02),
        title="Leading candidates + correct label (display only)",
    )
    timeline.legend(fontsize=8)
    timeline.grid(alpha=0.2)
    ranked = result["ranking"][:10]
    if not any(r["concept_id"] == asset["truth"] for r in ranked):
        ranked = ranked + [
            next(
                (r for r in result["ranking"] if r["concept_id"] == asset["truth"]),
                {
                    "concept_id": asset["truth"],
                    "name": asset["truth_name"],
                    "support": 0.0,
                },
            )
        ]
    bars.barh(
        [r["name"] for r in ranked][::-1],
        [r["support"] for r in ranked][::-1],
        color=[
            "#28734d" if r["concept_id"] == asset["truth"] else "#71839a"
            for r in ranked
        ][::-1],
    )
    bars.set(
        xlim=(0, 1),
        xlabel="Duration-weighted support",
        title="Overall ranking (top 10 + correct label)",
    )
    predicted = result["ranking"][0]["name"] if result["ranking"] else "No prediction"
    fig.suptitle(
        f"{asset['relative_path']}\nCorrect (user label): {asset['truth_name']} | Retrieved top: {predicted}",
        fontsize=13,
    )
    fig.supxlabel(
        f"Retrieval only, uncalibrated | {result['usable_windows']} usable / {len(rows)} windows | all {len(index.labels)} reference classes searched",
        fontsize=9,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def external_confusion(target, reports, index):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truths = sorted({r["truth"] for r in reports})
    predictions = sorted(
        {
            r["ranking"][0]["concept_id"] if r["ranking"] else "__no_prediction__"
            for r in reports
        }
    )
    matrix = np.zeros((len(truths), len(predictions)), dtype=int)
    for r in reports:
        p = r["ranking"][0]["concept_id"] if r["ranking"] else "__no_prediction__"
        matrix[truths.index(r["truth"]), predictions.index(p)] += 1
    names = lambda labels: [index.labels.get(c, c) for c in labels]
    labels = sorted(index.labels)
    with (target / "window_scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["audio", "start_s", "end_s", "status", *names(labels)])
        for report in reports:
            for window in report["windows"]:
                scores = {r["concept_id"]: r["support"] for r in window["ranking"]}
                writer.writerow(
                    [
                        report["relative_path"],
                        window["start_s"],
                        window["end_s"],
                        window["status"],
                        *[scores.get(c, 0.0) if scores else "" for c in labels],
                    ]
                )
    with (target / "song_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "audio",
                "correct",
                "predicted",
                "correct_rank",
                "usable_windows",
                "failed_windows",
            ]
        )
        for r in reports:
            writer.writerow(
                [
                    r["relative_path"],
                    r["truth_name"],
                    r["ranking"][0]["name"] if r["ranking"] else "No prediction",
                    r["truth_rank"],
                    r["usable_windows"],
                    r["failed_windows"],
                ]
            )
    fig, ax = plt.subplots(
        figsize=(max(9, len(predictions) * 0.6), 6), layout="constrained"
    )
    ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(
        range(len(predictions)), names(predictions), rotation=65, ha="right", fontsize=8
    )
    ax.set_yticks(range(len(truths)), names(truths))
    ax.set(
        xlabel="Retrieved top concept (all reference classes allowed)",
        ylabel="Correct user-supplied performance label",
        title="Handpicked full-performance confusion: one vote per file",
    )
    for i in range(len(truths)):
        for j in range(len(predictions)):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.savefig(target / "confusion_songs.png", dpi=140)
    plt.close(fig)


def evaluate_external(cfg, experiment):
    from ragsense.encoders.mert import FrozenMERT
    from ragsense.evaluation.retrieval import (
        classification_metrics,
        uncertainty,
        unique_duration,
    )
    from ragsense.features.cache import FeatureCache
    from ragsense.features.catalog import unit_summary
    from ragsense.retrieval.query import aggregate, search_many

    require_gpu(cfg)
    run, catalog, protection = protected_config(cfg)
    index, choice = frozen_index(run, experiment)
    out = ROOT / cfg["output_root"]
    target = out / experiment
    if (target / "COMPLETE").exists():
        receipt = json.loads((target / "COMPLETE").read_text())
        if receipt["report_sha256"] != file_hash(target / "report.json"):
            raise ValueError("External report checksum mismatch")
        previous = json.loads((target / "report.json").read_text())
        if previous["index_identity"] != index.manifest["build_identity"]:
            raise ValueError("External output index mismatch")
        print(f"External {experiment} already complete", flush=True)
        return previous
    if not {a["truth"] for a in protection["assets"]} <= set(index.labels):
        raise ValueError("Missing external label support")
    pipeline = dict(catalog.pipeline, dataset_root=cfg["root"])
    chunks = external_chunks(protection["assets"], pipeline)
    cache = FeatureCache(
        out / "features" / run["feature_protocol"],
        catalog.protocol,
        pipeline["cache_min_free_gib"],
        pipeline["cache_max_gib"],
    )
    save_json(cache.root / "protocol.json", catalog.protocol)
    lock = cache.root / ".writer.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    started = time.perf_counter()
    try:
        missing = any(cache.get(c, validate_arrays=False) is None for c in chunks)
        encoder = FrozenMERT(ROOT / pipeline["encoder_config"]) if missing else None
        coverage = encode_selection(
            chunks, pipeline, encoder, cache, cfg["write_queue"]
        )
    finally:
        lock.unlink(missing_ok=True)
    write_rows(out / "external_feature_coverage.jsonl", coverage)
    target.mkdir(parents=True, exist_ok=True)
    by_asset = defaultdict(list)
    for c in chunks:
        by_asset[c["inventory_id"]].append(c)
    reports = []
    for n, asset in enumerate(protection["assets"], 1):
        file_result = target / (asset["inventory_id"] + ".json")
        if file_result.exists():
            result = json.loads(file_result.read_text())
            if result["index_identity"] != index.manifest["build_identity"]:
                raise ValueError("Partial external output index mismatch")
            if not file_result.with_suffix(".png").exists():
                performance_plot(
                    file_result.with_suffix(".png"),
                    asset,
                    result["windows"],
                    result,
                    index,
                )
            reports.append(result)
            continue
        rows = by_asset[asset["inventory_id"]]
        scored = {}
        batch_size = run["query_batch_size"]
        for start in range(0, len(rows), batch_size):
            valid = []
            vectors = []
            identities = []
            for c in rows[start : start + batch_size]:
                info = cache.get(c, validate_arrays=False)
                if info is None:
                    raise ValueError("Incomplete external cache")
                if info["status"] != "ok":
                    scored[c["chronological_index"]] = {
                        "status": info["status"],
                        "reason": info["reason"],
                        "ranking": [],
                        "references": [],
                    }
                    continue
                key = info["cache_key"]
                with np.load(
                    cache.root / key[:2] / key / "features.npz", allow_pickle=False
                ) as data:
                    vectors.append(
                        unit_summary(
                            data["summary"],
                            index.manifest["dimension"],
                            run["norm_tolerance"],
                        )
                    )
                valid.append(c)
                identities.append(
                    {
                        "file_checksum": asset["file_checksum"],
                        "evidence_group": asset["evidence_group"],
                    }
                )
            for c, result in zip(
                valid,
                search_many(index, vectors, identities, choice["k"], batch_size),
                strict=True,
            ):
                scored[c["chronological_index"]] = result
        window_results = [
            dict(
                scored[c["chronological_index"]],
                start_s=c["start_s"],
                end_s=c["end_s"],
                valid_duration_s=c["valid_duration_s"],
            )
            for c in rows
        ]
        result = aggregate(window_results, index.labels)
        result.update(
            inventory_id=asset["inventory_id"],
            relative_path=asset["relative_path"],
            truth=asset["truth"],
            truth_name=asset["truth_name"],
            evidence_group=asset["evidence_group"],
            duration_s=asset["total_samples"] / pipeline["sample_rate"],
            windows=window_results,
            unique_covered_duration_s=unique_duration(window_results),
            truth_rank=next(
                (
                    i + 1
                    for i, r in enumerate(result["ranking"])
                    if r["concept_id"] == asset["truth"]
                ),
                None,
            ),
            index_identity=index.manifest["build_identity"],
            k=choice["k"],
            prediction_uses_ground_truth=False,
        )
        save_json(file_result, result)
        performance_plot(
            target / (asset["inventory_id"] + ".png"),
            asset,
            window_results,
            result,
            index,
        )
        reports.append(result)
        print(
            f"External {experiment} {n}/{len(protection['assets'])} complete: {asset['relative_path']}",
            flush=True,
        )
    groups = defaultdict(list)
    for r in reports:
        groups[r["evidence_group"]].append(r)
    grouped = []
    for group, assets in groups.items():
        if len({r["truth"] for r in assets}) != 1:
            raise ValueError("External group label conflict")
        row = aggregate(
            [dict(r, valid_duration_s=r["unique_covered_duration_s"]) for r in assets],
            index.labels,
        )
        row.update(evidence_group=group, truth=assets[0]["truth"])
        grouped.append(row)
    summary = {
        "experiment": experiment,
        "index_identity": index.manifest["build_identity"],
        "protection": run["protection"],
        "k": choice["k"],
        "files": len(reports),
        "class_labels": index.labels,
        "windows": len(chunks),
        "file_metrics": classification_metrics(reports),
        "group_metrics": classification_metrics(grouped),
        "group_bootstrap": uncertainty(grouped, run),
        "failures": sum(not r["ranking"] for r in reports),
        "seconds": time.perf_counter() - started,
        "code_sha256": file_hash(__file__),
        "limitations": [
            "External development validation, not pristine blind test",
            "No calibrated unknown rejection or named musical feature explanation",
            "All reference classes searched; scores comparative, not probabilities",
            "Fingerprint screening heuristic; external performer identities unresolved",
        ],
    }
    save_json(target / "report.json", summary)
    external_confusion(target, reports, index)
    save_json(target / "COMPLETE", {"report_sha256": file_hash(target / "report.json")})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["audit", "extract-development", "evaluate"])
    parser.add_argument("--config")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--experiment", choices=["primary", "combined"])
    args = parser.parse_args()
    cfg = settings(args.config)
    if args.action == "audit":
        audit(cfg)
    elif args.action == "evaluate":
        if not args.experiment:
            raise ValueError("Choose an experiment")
        print(json.dumps(evaluate_external(cfg, args.experiment), indent=2))
    else:
        if not args.all:
            raise ValueError("Full extraction requires --all")
        print(json.dumps(extract_development(cfg), indent=2))


if __name__ == "__main__":
    main()
