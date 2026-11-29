"""Basic group-level development evaluation, with sealed final roles inaccessible."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from meikural_v3.common import digest, file_hash, output, save_json, save_npz
from meikural_v3.data import Registry
from meikural_v3.features import Features
from meikural_v3.training import (
    calibration_record,
    load,
    metrics,
    role_groups,
    score,
    softmax,
)

ROLES = {"selection", "calibration_fit", "development_unknown"}


def ensemble_scores(models, extractor, groups, device="cpu"):
    members = [score(model, extractor, groups, device) for model in models]
    result = []
    for i, row in enumerate(members[0]):
        if any(member[i]["group"] != row["group"] for member in members):
            raise ValueError("Ensemble group mismatch")
        logits = np.asarray([member[i]["logits"] for member in members])
        # Independent seeds have unaligned axes; geometric tools use the first seed.
        embedding = np.asarray(members[0][i]["embedding"], dtype=float)
        embedding /= max(np.linalg.norm(embedding), 1e-12)
        result.append(
            dict(
                row,
                logits=logits.mean(0).tolist(),
                embedding=embedding.tolist(),
                disagreement=float(
                    np.mean((softmax(logits) - softmax(logits).mean(0)) ** 2)
                ),
            )
        )
    return result


def evaluate(cfg, role="selection", base=None, selected=None, limit=None):
    if role not in ROLES:
        raise ValueError("Only explicit development roles may be evaluated")
    models, release = load(cfg, base, cfg.get("evaluation_device", "cpu"))
    registry = Registry(cfg)
    extractor = Features(cfg, registry)
    if (
        release["registry_identity"] != registry.identity
        or release["feature_protocol"] != extractor.protocol
    ):
        raise ValueError("Release data/protocol drift")
    groups = role_groups(registry, role, selected)
    if limit is not None:
        if limit <= 0:
            raise ValueError("Positive evaluation limit required")
        groups = dict(sorted(groups.items())[:limit])
    successes, failures = [], []
    for group, rows in groups.items():
        try:
            successes.extend(
                ensemble_scores(
                    models,
                    extractor,
                    {group: rows},
                    cfg.get("evaluation_device", "cpu"),
                )
            )
        except (ValueError, OSError, RuntimeError) as error:
            failures.append(
                {"group": group, "truth": rows[0]["label_id"], "error": str(error)}
            )
    labels = release["labels"]
    scope = metrics(successes, labels)
    known_failures = [r for r in failures if r["truth"] in labels]
    known_total = scope["known_groups"] + len(known_failures)
    correct = sum(
        labels[int(np.argmax(r["logits"]))] == r["truth"]
        for r in successes
        if r["truth"] in labels
    )
    by_class = {}
    for row in successes + failures:
        if row["truth"] in labels:
            counts = by_class.setdefault(row["truth"], [0, 0])
            counts[1] += 1
            counts[0] += int(
                "logits" in row
                and labels[int(np.argmax(row["logits"]))] == row["truth"]
            )
    from meikural_v3.external import classification_report

    ranking_report = classification_report(successes, labels, failures)
    report = {
        **ranking_report,
        "role": role,
        "smoke": cfg["smoke"],
        "limited": limit is not None or selected is not None,
        "groups": len(groups),
        "known_groups": known_total,
        "unknown_groups": len(groups) - known_total,
        "correct": correct,
        "top1": correct / known_total if known_total else None,
        "macro_recall": float(np.mean([v[0] / v[1] for v in by_class.values()]))
        if by_class
        else None,
        "failures": failures,
        "rows": successes,
        "prediction_counts": dict(
            Counter(labels[int(np.argmax(r["logits"]))] for r in successes)
        ),
        "accepted_identities": 0,
        "novelty_status": "no_cross_fitted_detector_or_policy_thresholds",
        "identity": digest([release["identity"], role, sorted(groups)]),
        "release_sha256": file_hash(
            (Path(base) if base else output(cfg) / "models") / "release.json"
        ),
        "limitations": [
            "Development/mechanics evidence; not final or blind accuracy",
            "Sparse calibration; no supported identity or universal unknown claim",
            "Structure tasks unavailable until reviewed annotations and validation",
        ],
    }
    folder = (Path(base) if base else output(cfg) / "models") / "evaluation"
    folder.mkdir(exist_ok=True)
    path = folder / f"{role}_{report['identity'][:16]}.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("Existing evaluation differs; choose new version")
    save_json(path, report)
    return report


def build_memory(cfg, base=None, selected=None):
    models, release = load(cfg, base, cfg.get("evaluation_device", "cpu"))
    registry = Registry(cfg)
    extractor = Features(cfg, registry)
    groups = role_groups(registry, "fit", selected)
    for row in release.get("extra_rows", []):
        groups[row["evidence_group"]] = [row]
    if set(groups) != set(release["fit_groups"]):
        raise ValueError("Training memory requires complete fitted-group coverage")
    rows = ensemble_scores(
        models, extractor, groups, cfg.get("evaluation_device", "cpu")
    )
    folder = Path(base) if base else output(cfg) / "models"
    destination = folder / "memory.npz"
    metadata = folder / "memory.json"
    if metadata.exists():
        old = json.loads(metadata.read_text())
        if (
            old["release_identity"] != release["identity"]
            or file_hash(destination) != old["payload_sha256"]
        ):
            raise ValueError("Memory identity/corruption mismatch")
        return old
    save_npz(
        destination, embeddings=np.asarray([r["embedding"] for r in rows], np.float32)
    )
    for row in rows:
        source = groups[row["group"]][0]
        row.update(
            asset_id=source["inventory_id"],
            checksum=source["file_checksum"],
            role="fit",
        )
    result = {
        "release_identity": release["identity"],
        "feature_protocol": extractor.protocol,
        "rows": rows,
        "payload_sha256": file_hash(destination),
        "status": "complete_training_only",
    }
    save_json(metadata, result)
    return result


def calibrate(cfg, base=None):
    models, release = load(cfg, base, cfg.get("evaluation_device", "cpu"))
    if cfg["smoke"]:
        raise ValueError("Smoke releases cannot acquire deployment calibration")
    registry = Registry(cfg)
    extractor = Features(cfg, registry)
    rows = ensemble_scores(
        models,
        extractor,
        role_groups(registry, "calibration_fit"),
        cfg.get("evaluation_device", "cpu"),
    )
    known = [r for r in rows if r["truth"] in release["labels"]]
    result = calibration_record(
        np.asarray([r["logits"] for r in known]),
        [r["truth"] for r in known],
        release["labels"],
    )
    folder = Path(base) if base else output(cfg) / "models"
    result.update(
        release_identity=release["identity"],
        scope="empirical fitted-temperature residuals; no conformal coverage guarantee",
        acceptance_enabled=False,
    )
    dest = folder / "calibration.json"
    if dest.exists() and json.loads(dest.read_text()) != result:
        raise ValueError("Calibration already frozen with different result")
    save_json(dest, result)
    return result
