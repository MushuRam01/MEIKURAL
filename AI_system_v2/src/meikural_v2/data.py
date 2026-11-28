"""Versioned recording roles; never split overlapping windows independently."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from meikural_v2.common import (
    ROOT,
    digest,
    feature_protocol,
    file_hash,
    output,
    read_rows,
    save_json,
    write_rows,
)


def inventory(cfg):
    from ragsense.features.catalog import Catalog, load_settings

    c = Catalog(load_settings(ROOT / cfg["retrieval_config"]))
    original = ROOT / cfg["development_manifest"]
    development = json.loads(original.read_text())
    by = {}
    for row in development["rows"]:
        asset = row["inventory_id"]
        if asset in by and by[asset]["role"] != row["role"]:
            raise ValueError("Mixed recording roles")
        by[asset] = row
    rows = []
    for asset, row in sorted(by.items()):
        source = c.records[asset]
        if not c.allowed(source):
            raise ValueError("Quarantined asset in development")
        if row["role"] == "train" and (
            not source["combined_fit_eligible"]
            or source["data_role"] == "evaluation_only"
        ):
            raise ValueError("Protected training asset")
        rows.append(
            {
                "inventory_id": asset,
                "source_path": source["source_path"],
                "file_checksum": source["file_checksum"],
                "evidence_group": row["evidence_group"],
                "role": row["role"],
                "label_id": row["label_id"],
                "label": development["names"].get(
                    row["label_id"], source["final_label"]["name_canonical"]
                ),
                "source_dataset": source["source_dataset"],
                "principal_artist": source.get("principal_artist"),
            }
        )
    groups = {}
    for r in rows:
        previous = groups.setdefault(r["evidence_group"], r["role"])
        if previous != r["role"]:
            raise ValueError("A duplicate/parent group crosses roles")
    base = output(cfg)
    base.mkdir(parents=True, exist_ok=True)
    identity = digest([rows, file_hash(original), cfg["retrieval_config"]])
    marker = base / "inventory.json"
    report = {
        "identity": identity,
        "recordings": len(rows),
        "roles": dict(Counter(r["role"] for r in rows)),
        "group_roles": dict(Counter(groups.values())),
        "development_sha256": file_hash(original),
        "names": development["names"],
        "labels": development["labels"],
        "limitations": [
            "Combined HF artists unresolved; not an artist-disjoint benchmark",
            "Final/OOD tests sealed",
            "External handpicked labels excluded from fitting and tuning",
        ],
    }
    if marker.exists() and json.loads(marker.read_text())["identity"] != identity:
        raise ValueError("Inventory changed; choose new version")
    write_rows(base / "recordings.jsonl", rows)
    save_json(marker, report)
    return rows, report


def _extract(task):
    cfg, row = task
    from meikural_v2.features import extract

    if file_hash(row["source_path"]) != row["file_checksum"]:
        raise ValueError("Original source checksum changed")
    data, meta = extract(row["source_path"], cfg)
    return {
        "inventory_id": row["inventory_id"],
        "usable_windows": len(data["X"]),
        "failed_windows": len(meta["window_failures"]),
        "tonic_hz": meta["tonic_hz"],
    }


def prepare(cfg, limit=None):
    rows, report = inventory(cfg)
    selected = rows if limit is None else rows[:limit]
    results = []
    failures = []
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        futures = {pool.submit(_extract, (cfg, r)): r for r in selected}
        for i, future in enumerate(as_completed(futures), 1):
            r = futures[future]
            try:
                results.append(future.result())
            except Exception as error:  # noqa: BLE001 — record worker failure and refuse full fitting
                failures.append(
                    {
                        "inventory_id": r["inventory_id"],
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )
            print(
                f"[{i}/{len(selected)}] {r['inventory_id']}: {results[-1]['usable_windows'] if results and results[-1]['inventory_id'] == r['inventory_id'] else 'FAILED'}",
                flush=True,
            )
            save_json(
                output(cfg) / "preparation.json",
                {
                    "protocol": feature_protocol(cfg),
                    "results": results,
                    "failures": failures,
                    "complete": i == len(selected),
                    "limited": limit is not None,
                },
            )
    if failures:
        raise RuntimeError(
            f"{len(failures)} extraction failures; see preparation.json. No automatic omission."
        )
    return report


def matrix(cfg):
    from meikural_v2.features import extract

    base = output(cfg)
    if not (base / "preparation.json").exists():
        raise ValueError("Run prepare first")
    preparation = json.loads((base / "preparation.json").read_text())
    if not preparation["complete"] or preparation["limited"] or preparation["failures"]:
        raise ValueError("Full preparation incomplete")
    recordings = read_rows(base / "recordings.jsonl")
    old = json.loads((ROOT / cfg["development_manifest"]).read_text())
    with np.load(
        (ROOT / cfg["development_manifest"]).with_suffix(".npz"), allow_pickle=False
    ) as f:
        oldX = f["X"]
    positions = {
        (r["inventory_id"], round(r["start_s"], 2)): i
        for i, r in enumerate(old["rows"])
    }
    X = []
    M = []
    rows = []
    failed = []
    for r in recordings:
        z, meta = extract(r["source_path"], cfg)
        for i, (start, end) in enumerate(zip(z["start_s"], z["end_s"])):
            key = (r["inventory_id"], round(float(start), 2))
            if key not in positions:
                raise ValueError("Pitch/MERT windows do not align")
            X.append(z["X"][i])
            M.append(oldX[positions[key]])
            rows.append(
                dict(
                    r,
                    start_s=float(start),
                    end_s=float(end),
                    valid_duration_s=float(end - start),
                )
            )
        failed.extend(dict(r, **f) for f in meta["window_failures"])
    return (
        np.stack(X).astype(np.float32),
        np.stack(M).astype(np.float32),
        rows,
        old,
        failed,
    )
