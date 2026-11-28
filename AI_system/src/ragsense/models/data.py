"""Protected cache export and independent selection/calibration group assignment."""

import json
from collections import Counter, defaultdict

import numpy as np
from ragsense.common import ROOT, digest, file_hash, save_json
from ragsense.features.catalog import Catalog, load_settings
from ragsense.runtime import output


def same_training_settings(saved, current):
    return all(
        saved[key] == current[key]
        for key in ("version", "retrieval_config", "seed", "training")
    )


def validation_roles(records, experiment, fraction, seed):
    by = defaultdict(set)
    for r in records.values():
        if (
            r[experiment + "_split"] == "validation"
            and r[experiment + "_evaluation_scope"] == "known"
        ):
            by[r["final_label"]["concept_id"]].add(r["leakage_group"])
    roles = {}
    for label, groups in sorted(by.items()):
        ordered = sorted(groups, key=lambda g: digest([seed, g]))
        n = (
            round(len(ordered) * fraction)
            if len(ordered) > 1
            else int(int(digest([seed, label])[:8], 16) % 2 == 0)
        )
        n = max(1, min(len(ordered) - 1, n)) if len(ordered) > 1 else n
        roles.update(
            {g: "selection" if i < n else "calibration" for i, g in enumerate(ordered)}
        )
    if not {"selection", "calibration"} <= set(roles.values()):
        raise ValueError(
            "Not enough validation groups for independent selection/calibration"
        )
    return roles


def parent_weights(rows):
    duration = Counter()
    assets = defaultdict(set)
    groups = defaultdict(set)
    for r in rows:
        duration[r["inventory_id"]] += r["valid_duration_s"]
        assets[r["evidence_group"]].add(r["inventory_id"])
        groups[r["label_id"]].add(r["evidence_group"])
    w = np.asarray(
        [
            r["valid_duration_s"]
            / duration[r["inventory_id"]]
            / len(assets[r["evidence_group"]])
            / len(groups[r["label_id"]])
            for r in rows
        ],
        dtype=np.float64,
    )
    return (w / w.mean()).astype(np.float32)


def prepare(cfg, experiment):
    settings = load_settings(ROOT / cfg["retrieval_config"])
    catalog = Catalog(settings)
    records = {k: r for k, r in catalog.records.items() if catalog.allowed(r)}
    roles = validation_roles(
        records, experiment, cfg["training"]["selection_fraction"], cfg["seed"]
    )
    labels = sorted(
        {
            r["final_label"]["concept_id"]
            for r in records.values()
            if r[experiment + "_fit_eligible"]
        }
    )
    names = {
        r["final_label"]["concept_id"]: r["final_label"]["name_canonical"]
        for r in records.values()
        if r["final_label"] and r["final_label"]["concept_id"] in labels
    }
    arrays = []
    rows = []
    for chunk in catalog.chunks:
        r = records.get(chunk["inventory_id"])
        if r is None:
            continue
        split = r[experiment + "_split"]
        if split not in {"train", "validation", "ood_validation"}:
            continue
        if split == "train" and (
            not r[experiment + "_fit_eligible"] or r["data_role"] == "evaluation_only"
        ):
            raise ValueError("Protected/noneligible fitting source")
        if split == "ood_validation" and r["data_role"] == "evaluation_only":
            raise ValueError("Reserved original test cannot calibrate")
        z, _info = catalog.read(chunk)
        role = (
            "train"
            if split == "train"
            else roles.get(r["leakage_group"], "ood_calibration")
        )
        if z is None:
            raise ValueError(
                "Feature failure requires explicit denominator handling before fitting"
            )
        arrays.append(z)
        rows.append(
            {
                "inventory_id": r["inventory_id"],
                "evidence_group": r["leakage_group"],
                "label_id": r["final_label"]["concept_id"],
                "role": role,
                "start_s": chunk["start_s"],
                "end_s": chunk["end_s"],
                "valid_duration_s": chunk["valid_duration_s"],
                "chronological_index": chunk["chronological_index"],
                "chunk_id": chunk["chunk_id"],
                "file_checksum": r["file_checksum"],
            }
        )
    X = np.stack(arrays).astype(np.float32)
    group_role_sets = defaultdict(set)
    for row in rows:
        group_role_sets[row["evidence_group"]].add(row["role"])
    if any(len(values) != 1 for values in group_role_sets.values()):
        raise ValueError(
            "Parent/duplicate group crosses learning/selection/calibration roles"
        )
    base = output(cfg, experiment)
    base.mkdir(parents=True, exist_ok=True)
    identity = digest([cfg, experiment, catalog.report, settings, roles])
    path = base / "development.npz"
    meta = base / "development.json"
    if path.exists():
        previous = json.loads(meta.read_text())
        if previous["identity"] != identity or previous["npz_sha256"] != file_hash(
            path
        ):
            raise ValueError(
                "Existing development export differs; select a new system version"
            )
        return X, rows, previous
    np.savez_compressed(path, X=X)
    result = {
        "identity": identity,
        "labels": labels,
        "names": names,
        "rows": rows,
        "roles": dict(Counter(r["role"] for r in rows)),
        "group_roles": roles,
        "feature_protocol": settings["feature_protocol"],
        "protection": settings.get("protection"),
        "stage_recordings_sha256": catalog.report["recordings_sha256"],
        "npz_sha256": file_hash(path),
    }
    save_json(meta, result)
    return X, rows, result


def load_development(cfg, experiment):
    base = output(cfg, experiment)
    meta = json.loads((base / "development.json").read_text())
    if file_hash(base / "development.npz") != meta["npz_sha256"]:
        raise ValueError("Development feature checksum mismatch")
    with np.load(base / "development.npz", allow_pickle=False) as data:
        X = data["X"]
    return X, meta["rows"], meta


def group_scores(scores, rows, role):
    assets = defaultdict(list)
    for i, r in enumerate(rows):
        if r["role"] == role:
            assets[r["inventory_id"]].append(i)
    groups = defaultdict(list)
    for indices in assets.values():
        duration = np.array([rows[i]["valid_duration_s"] for i in indices])
        vector = np.average(scores[indices], axis=0, weights=duration)
        r = rows[indices[0]]
        groups[r["evidence_group"]].append((vector, r["label_id"]))
    output_rows = []
    for group, values in sorted(groups.items()):
        if len({label for _, label in values}) != 1:
            raise ValueError("Conflicting labels in evidence group")
        output_rows.append(
            {
                "evidence_group": group,
                "truth": values[0][1],
                "scores": np.mean([v for v, _ in values], axis=0),
            }
        )
    return output_rows
