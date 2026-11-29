"""Prepare V4 music inputs only. Full extraction requires explicit --all."""

import argparse
import collections
import concurrent.futures
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "AI_system_v4"), str(ROOT / "AI_system/src")]

import numpy as np
from meikural.preprocessing import (
    atomic_npz,
    load_payload,
    prepare_recording,
    protocol,
    validate_receipt,
)
from ragsense.common import digest, file_hash, read_rows, save_json
from scripts.prepare_dataset import check_roles, verify, writer

DEVELOPMENT_ROLES = {
    "fit",
    "selection",
    "calibration_fit",
    "policy_validation",
    "release_audit",
    "development_unknown",
    "unknown_policy",
    "unknown_audit",
}


def load_inputs(settings):
    root = (ROOT / settings["dataset"]).resolve()
    folder = (root / "current").resolve()
    verify(folder, source_hashes=False)
    rows = read_rows(folder / "performances.jsonl")
    check_roles(rows)
    chunks = read_rows(folder / "chunks.jsonl")
    grouped = collections.defaultdict(list)
    for chunk in chunks:
        grouped[chunk["performance_id"]].append(chunk)
    cfg = json.loads((folder / "preprocessing.json").read_text())
    header = json.loads((folder / "_dataset.json").read_text())
    return folder, rows, grouped, cfg, header


def write_registry(folder, source, rows, chunks, receipts):
    """New derived DB; the immutable source registry is never opened for writing."""
    temporary = folder / ".registry_next.sqlite"
    temporary.unlink(missing_ok=True)
    with (
        sqlite3.connect(
            f"file:{source / 'registry.sqlite'}?mode=ro", uri=True
        ) as original,
        sqlite3.connect(temporary) as db,
    ):
        original.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE features(feature_id TEXT PRIMARY KEY,chunk_id TEXT REFERENCES chunks,performance_id TEXT NOT NULL REFERENCES performances,
            feature_type TEXT NOT NULL,file_path TEXT NOT NULL,shape_json TEXT,extractor_version TEXT NOT NULL,checksum TEXT NOT NULL);
        CREATE TABLE preparation(performance_id TEXT PRIMARY KEY REFERENCES performances,status TEXT NOT NULL,receipt_path TEXT NOT NULL,receipt_sha256 TEXT NOT NULL);
        """)
        for row in rows:
            pid = row["performance_id"]
            metadata = json.loads(json.dumps(row))
            metadata["audio_path"] = os.path.relpath(source / row["audio_path"], folder)
            for sidecar in metadata["sidecars"]:
                previous_path = sidecar["path"]
                sidecar["path"] = os.path.relpath(source / previous_path, folder)
                db.execute(
                    "UPDATE sidecars SET path=? WHERE performance_id=? AND path=?",
                    (sidecar["path"], pid, previous_path),
                )
            if metadata["provided_tonic"] and not os.path.isabs(
                metadata["provided_tonic"]["source"]
            ):
                metadata["provided_tonic"]["source"] = os.path.relpath(
                    source / metadata["provided_tonic"]["source"], folder
                )
            if metadata.get("source_fingerprint"):
                metadata["source_fingerprint"]["path"] = os.path.relpath(
                    source / metadata["source_fingerprint"]["path"], folder
                )
            db.execute(
                "UPDATE performances SET audio_path=?,metadata_json=? WHERE performance_id=?",
                (metadata["audio_path"], json.dumps(metadata), pid),
            )
            db.execute(
                "UPDATE tonics SET provenance_json=? WHERE performance_id=?",
                (
                    json.dumps(
                        {"provided": metadata["provided_tonic"], "estimated": None}
                    ),
                    pid,
                ),
            )
            if pid not in receipts:
                continue
            meta = receipts[pid]
            base = folder / "recordings" / pid
            db.execute(
                "UPDATE tonics SET estimated_hz=?,provenance_json=? WHERE performance_id=?",
                (
                    meta["tonic"]["hz"],
                    json.dumps(
                        {
                            "provided": metadata["provided_tonic"],
                            "estimated": meta["tonic"],
                        }
                    ),
                    pid,
                ),
            )
            metadata.update(
                estimated_tonic_hz=meta["tonic"]["hz"],
                estimated_tonic_status=meta["tonic"]["status"],
            )
            db.execute(
                "UPDATE performances SET metadata_json=? WHERE performance_id=?",
                (json.dumps(metadata), pid),
            )
            db.execute(
                "INSERT INTO preparation VALUES(?,?,?,?)",
                (
                    pid,
                    "complete_with_unavailable_features"
                    if any(e["status"] != "ready" for e in meta["chunks"])
                    else "complete",
                    str((base / "receipt.json").relative_to(folder)),
                    file_hash(base / "receipt.json"),
                ),
            )
            db.execute(
                "INSERT INTO features VALUES(?,?,?,?,?,?,?,?)",
                (
                    "feature-" + digest([pid, meta["protocol"], "pitch"]),
                    None,
                    pid,
                    "absolute_pitch_contour_and_melodic_descriptor",
                    str((base / "contour.npz").relative_to(folder)),
                    None,
                    meta["protocol"],
                    meta["files"]["contour.npz"],
                ),
            )
            dimensions = {c["chunk_id"]: c["stft_shape"] for c in chunks[pid]}
            for entry in meta["chunks"]:
                kind = (
                    "tonic_relative_stft_with_masks_onsets_descriptor"
                    if entry["status"] == "ready"
                    else "partial_chunk_without_cnn_input"
                )
                db.execute(
                    "INSERT INTO features VALUES(?,?,?,?,?,?,?,?)",
                    (
                        "feature-" + digest([entry["chunk_id"], meta["protocol"]]),
                        entry["chunk_id"],
                        pid,
                        kind,
                        str((base / entry["path"]).relative_to(folder)),
                        json.dumps(dimensions[entry["chunk_id"]])
                        if entry["status"] == "ready"
                        else None,
                        meta["protocol"],
                        entry["sha256"],
                    ),
                )
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchall()
        ):
            raise ValueError("Derived registry integrity failure")
    os.replace(temporary, folder / "registry.sqlite")


def build_baseline_memory(folder, rows, receipts):
    fitting = [r for r in rows if r["eligible_for_fitting"] and r["role"] == "fit"]
    missing = [
        r["performance_id"] for r in fitting if r["performance_id"] not in receipts
    ]
    if missing:
        result = {
            "status": "unavailable",
            "reason": "complete fitting receipt coverage required",
            "missing_fitting_assets": len(missing),
        }
        save_json(folder / "fitting_baseline.json", result)
        return result
    (
        vectors,
        ids,
        groups,
        masks,
        chunk_vectors,
        chunk_ids,
        chunk_parents,
        chunk_masks,
    ) = [], [], [], [], [], [], [], []
    excluded = []
    for row in fitting:
        pid = row["performance_id"]
        meta = receipts[pid]
        base = folder / "recordings" / pid
        data = load_payload(base / "contour.npz", meta["files"]["contour.npz"])
        if not data["descriptor_valid"][:2].all():
            excluded.append(
                {
                    "performance_id": pid,
                    "reason": "insufficient voiced relative pitch or unavailable global Sa",
                }
            )
            continue
        vectors.append(data["descriptor"])
        ids.append(pid)
        groups.append(row["parent_group_id"])
        masks.append(data["descriptor_valid"])
        for entry in meta["chunks"]:
            data = load_payload(base / entry["path"], entry["sha256"])
            if data["descriptor_valid"][:2].all():
                chunk_vectors.append(data["descriptor"])
                chunk_ids.append(entry["chunk_id"])
                chunk_parents.append(pid)
                chunk_masks.append(data["descriptor_valid"])
    if not vectors:
        result = {
            "status": "unavailable",
            "reason": "no fitting assets have usable melodic descriptors",
            "excluded": excluded,
        }
        save_json(folder / "fitting_baseline.json", result)
        return result
    size = len(vectors[0])
    path = folder / "fitting_baseline.npz"
    atomic_npz(
        path,
        performance_vectors=np.stack(vectors),
        performance_ids=np.asarray(ids),
        parent_group_ids=np.asarray(groups),
        performance_valid_blocks=np.stack(masks),
        chunk_vectors=np.stack(chunk_vectors)
        if chunk_vectors
        else np.empty((0, size), np.float32),
        chunk_ids=np.asarray(chunk_ids, dtype=str),
        chunk_performance_ids=np.asarray(chunk_parents, dtype=str),
        chunk_valid_blocks=np.stack(chunk_masks)
        if chunk_masks
        else np.empty((0, 3), bool),
    )
    result = {
        "status": "ready",
        "path": path.name,
        "sha256": file_hash(path),
        "space_id": "melodic-" + folder.name,
        "dimension": size,
        "fitting_assets_reviewed": len(fitting),
        "indexed_performances": len(ids),
        "indexed_chunks": len(chunk_ids),
        "excluded": excluded,
        "metric": "cosine on shared valid blocks only; renormalise after applying both validity masks",
        "model": "training_free",
        "scientific_status": "unvalidated_baseline",
        "recording_receipts": {
            r["performance_id"]: file_hash(
                folder / "recordings" / r["performance_id"] / "receipt.json"
            )
            for r in fitting
        },
    }
    save_json(folder / "fitting_baseline.json", result)
    return result


def cnn_support(rows, receipts):
    fitting = [r for r in rows if r["role"] == "fit" and r["eligible_for_fitting"]]
    available = [
        r
        for r in fitting
        if r["performance_id"] in receipts
        and any(e["status"] == "ready" for e in receipts[r["performance_id"]]["chunks"])
    ]
    concepts = {r["label_id"] for r in fitting}
    supported = {r["label_id"] for r in available}
    missing = sum(r["performance_id"] not in receipts for r in fitting)
    return {
        "fitting_assets": len(fitting),
        "fitting_receipts_missing": missing,
        "fitting_assets_with_cnn": len(available),
        "fitting_assets_prepared_without_cnn": len(fitting) - missing - len(available),
        "concepts": len(concepts),
        "concepts_with_cnn": len(supported),
        "concepts_without_cnn": sorted(concepts - supported),
        "status": "inputs_available"
        if not missing and concepts == supported
        else "incomplete_or_missing_concept_support",
    }


def worker_init():
    # Limit BLAS oversubscription while separate recordings run in parallel.
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def prepare_one(row, chunks, cfg, settings, folder, preprocessing_id, verify_only):
    pid = row["performance_id"]
    if verify_only:
        if file_hash(row["source_path"]) != row["audio_sha256"]:
            raise ValueError("Source audio checksum changed")
        expected = digest([preprocessing_id, row["audio_sha256"], chunks])
        return validate_receipt(folder / "recordings" / pid, expected)
    return prepare_recording(
        row,
        chunks,
        cfg,
        settings,
        folder,
        preprocessing_id,
        lambda msg: print(f"{pid}: {msg}", flush=True),
    )


def run(settings, args):
    if not set(settings["roles"]) <= DEVELOPMENT_ROLES:
        raise ValueError("Music config contains protected/non-development roles")
    source, rows, chunks, cfg, header = load_inputs(settings)
    roles = set(args.roles or settings["roles"])
    if not roles <= DEVELOPMENT_ROLES:
        raise ValueError("Only admitted development roles can be bulk prepared")
    selected = [r for r in rows if r["role"] in roles]
    if args.performance_id:
        wanted = set(args.performance_id)
        selected = [r for r in selected if r["performance_id"] in wanted]
        if {r["performance_id"] for r in selected} != wanted:
            raise ValueError(
                "Unknown or protected performance IDs; no silent promotion to development"
            )
    if args.limit:
        selected = selected[: args.limit]
    if not selected:
        raise ValueError("No eligible recordings selected")
    preprocessing_id, details = protocol(settings, cfg)
    output = (ROOT / settings["output"]).resolve()
    if not output.is_relative_to((ROOT / "data/v4/music").resolve()):
        raise ValueError("Music outputs must stay under data/v4/music")
    folder = output / preprocessing_id
    folder.mkdir(parents=True, exist_ok=True)
    protocol_path = folder / "protocol.json"
    snapshot = {
        "id": preprocessing_id,
        "extraction": details,
        "dataset_identity": header["identity"],
    }
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != snapshot:
        raise ValueError(
            "Feature source dataset changed; version settings before reuse"
        )
    save_json(protocol_path, snapshot)
    receipts, failures = {}, []
    with writer(folder / ".prepare.lock"):
        full_ids = {r["performance_id"] for r in rows if r["role"] in DEVELOPMENT_ROLES}
        status = {
            "protocol": preprocessing_id,
            "output": str(folder.relative_to(ROOT)),
            "selected": len(selected),
            "roles": sorted(roles),
            "state": "running",
            "prepared": 0,
            "failures": failures,
            "smoke_or_partial": {r["performance_id"] for r in selected} != full_ids,
        }
        save_json(folder / "status.json", status)
        workers = getattr(args, "workers", 4)
        if not 1 <= workers <= 4:
            raise ValueError("Use one to four preparation workers")
        status["workers"] = workers
        # Long recordings first prevents a long serial tail at the end of preparation.
        selected.sort(key=lambda row: row["duration_seconds"], reverse=True)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=worker_init,
        ) as executor:
            pending = {
                executor.submit(
                    prepare_one,
                    row,
                    chunks[row["performance_id"]],
                    cfg,
                    settings,
                    folder,
                    preprocessing_id,
                    args.verify,
                ): row["performance_id"]
                for row in selected
            }
            for i, future in enumerate(concurrent.futures.as_completed(pending), 1):
                pid = pending[future]
                try:
                    receipts[pid] = future.result()
                except (
                    ValueError,
                    RuntimeError,
                    OSError,
                    subprocess.SubprocessError,
                ) as error:
                    failures.append({"performance_id": pid, "error": str(error)})
                    print(f"FAILED {pid}: {error}", flush=True)
                print(
                    f"Prepared {i}/{len(selected)}; failures={len(failures)}; {pid}",
                    flush=True,
                )
                status.update(prepared=len(receipts), failures=failures)
                save_json(folder / "status.json", status)
        # Rebuild the derived view from every validated completed receipt, including previous bounded runs.
        for row in rows:
            pid = row["performance_id"]
            if (
                row["role"] in DEVELOPMENT_ROLES
                and pid not in receipts
                and (folder / "recordings" / pid / "COMPLETE.json").exists()
            ):
                expected = digest([preprocessing_id, row["audio_sha256"], chunks[pid]])
                if file_hash(row["source_path"]) != row["audio_sha256"]:
                    raise ValueError("Source audio checksum changed")
                receipts[pid] = validate_receipt(folder / "recordings" / pid, expected)
        write_registry(folder, source, rows, chunks, receipts)
        baseline = build_baseline_memory(folder, rows, receipts)
        status.update(
            state="failed" if failures else "selected_scope_complete",
            total_cached=len(receipts),
            cnn_ready_chunks=sum(
                e["status"] == "ready" for m in receipts.values() for e in m["chunks"]
            ),
            cnn_unavailable_chunks=sum(
                e["status"] != "ready" for m in receipts.values() for e in m["chunks"]
            ),
            baseline_memory=baseline,
            cnn_support=cnn_support(rows, receipts),
        )
        save_json(folder / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "AI_system_v4/configs/music.json")
    )
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--limit", type=int)
    parser.add_argument("--roles", nargs="+", choices=sorted(DEVELOPMENT_ROLES))
    parser.add_argument("--performance-id", action="append")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    settings = json.loads(Path(args.config).read_text())
    result = run(settings, args)
    print(json.dumps(result, indent=2), flush=True)
    if result["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
