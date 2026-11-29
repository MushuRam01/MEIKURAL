"""Versioned protected external evaluation; labels are joined after audio prediction."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from meikural_v3.common import ROOT, digest, file_hash, freeze_json, output
from meikural_v3.data import Registry
from meikural_v3.features import Features
from meikural_v3.training import load


def audit_external(source_config):
    from ragsense.evaluation.handpicked import audit

    source = json.loads(Path(source_config).read_text())
    for field in ("output_root", "retrieval_run_config"):
        if (
            not (ROOT / source[field])
            .resolve()
            .is_relative_to((ROOT / "AI_system_v3/artifacts").resolve())
        ):
            raise ValueError("New external audits must write only under V3 artifacts")
    if source["version"] in ("handpicked_v1", "handpicked_v2"):
        raise ValueError("Choose a new external audit version")
    return audit(source)


def freeze_handpicked(cfg, source_config=None):
    registry = Registry(cfg)
    registry.assert_external_stable()
    evidence = registry.evaluation_external
    if source_config:
        from ragsense.evaluation.handpicked import protected_config

        source = json.loads(Path(source_config).read_text())
        _, _, evidence = protected_config(source)
        additionally_excluded = set()
        if cfg.get("role_overlay"):
            additionally_excluded = set(
                json.loads((ROOT / cfg["role_overlay"]).read_text()).get(
                    "exclude_groups", []
                )
            )
        if (
            not set(evidence["excluded_evidence_groups"])
            <= registry.catalog.excluded_groups | additionally_excluded
        ):
            raise ValueError(
                "New evaluation overlaps unexcluded source parents; prepare a newly protected training snapshot before evaluating this release"
            )
    rows = [
        {
            key: row[key]
            for key in (
                "inventory_id",
                "source_path",
                "file_checksum",
                "evidence_group",
                "truth",
                "truth_name",
                "duration_seconds",
            )
        }
        for row in evidence["assets"]
    ]
    document = {
        "version": evidence["version"] + "_v3",
        "scope": "external_evaluation_with_exposure_declared_by_manifest"
        if source_config
        else "previously_exposed_external_development_validation",
        "learning_allowed": False,
        "protection_sha256": digest(evidence),
        "registry_identity": registry.identity,
        "rows": rows,
    }
    document["identity"] = digest(document)
    return freeze_json(
        output(cfg)
        / (
            "external/manifest_" + document["identity"][:16] + ".json"
            if source_config
            else "external/manifest.json"
        ),
        document,
    )


def classification_report(rows, labels, failures=()):
    known = [r for r in rows if r["truth"] in labels]
    known_failures = [r for r in failures if r["truth"] in labels]
    by_class, confusion = defaultdict(lambda: [0, 0]), defaultdict(int)
    hits = {1: 0, 3: 0, 5: 0}
    for row in known:
        if len(row["logits"]) != len(labels) or not np.isfinite(row["logits"]).all():
            raise ValueError("Finite full-roster predictions required")
        order = [
            labels[i] for i in np.argsort(-np.asarray(row["logits"]), kind="stable")
        ]
        for k in hits:
            hits[k] += row["truth"] in order[:k]
        by_class[row["truth"]][0] += row["truth"] == order[0]
        by_class[row["truth"]][1] += 1
        confusion[(row["truth"], order[0])] += 1
    for row in known_failures:
        by_class[row["truth"]][1] += 1
    denominator = len(known) + len(known_failures)
    return {
        "groups": len(rows) + len(failures),
        "known_groups": denominator,
        "unknown_groups": len(rows) + len(failures) - denominator,
        **{
            f"top{k}": count / denominator if denominator else None
            for k, count in hits.items()
        },
        "macro_recall": float(
            np.mean([correct / total for correct, total in by_class.values()])
        )
        if by_class
        else None,
        "per_class": {
            key: {"correct": value[0], "groups": value[1]}
            for key, value in sorted(by_class.items())
        },
        "confusion": [
            {"truth": a, "prediction": b, "groups": n}
            for (a, b), n in sorted(confusion.items())
        ],
        "failures": list(failures),
    }


def predict_audio(models, extractor, path, device):
    receipt = extractor.prepare(path)
    windows, _ = extractor.load(receipt, device, audio_path=path)
    with torch.inference_mode():
        return (
            torch.stack([model(windows)["logits"].float() for model in models])
            .mean(0)
            .cpu()
            .tolist()
        )


def evaluate_handpicked(cfg, limit=None, base=None, source_config=None):
    if limit is not None and limit <= 0:
        raise ValueError("Positive external limit required")
    manifest = (
        freeze_handpicked(cfg, source_config)
        if source_config
        else freeze_handpicked(cfg)
    )
    models, release = load(cfg, base, cfg.get("evaluation_device", "cpu"))
    if release["registry_identity"] != manifest["registry_identity"]:
        raise ValueError("External manifest belongs to another registry")
    extractor = Features(cfg, Registry(cfg))
    if extractor.protocol != release["feature_protocol"]:
        raise ValueError("External feature protocol differs from the fitted release")
    by_group = defaultdict(list)
    for row in manifest["rows"]:
        by_group[row["evidence_group"]].append(row)
    groups = sorted(by_group)[:limit] if limit else sorted(by_group)
    folder = output(cfg) / "external" / release["identity"] / manifest["identity"]
    predictions, failures = [], []
    for group in groups:
        assets = by_group[group]
        if len({r["truth"] for r in assets}) != 1:
            raise ValueError(
                "Conflicting whole-performance labels within an external parent"
            )
        try:
            vectors = []
            for row in assets:
                if file_hash(row["source_path"]) != row["file_checksum"]:
                    raise ValueError("External source changed")
                receipt = folder / "predictions" / (row["inventory_id"] + ".json")
                if receipt.exists():
                    saved = json.loads(receipt.read_text())
                    if (
                        saved["manifest"] != manifest["identity"]
                        or saved["release"] != release["identity"]
                        or saved["checksum"] != row["file_checksum"]
                    ):
                        raise ValueError("External prediction receipt drift")
                    if saved.get("identity") != digest(
                        {k: v for k, v in saved.items() if k != "identity"}
                    ):
                        raise ValueError("External prediction receipt corruption")
                    logits = saved["logits"]
                else:
                    # The prediction function receives no truth, folder label or candidate subset.
                    logits = predict_audio(
                        models,
                        extractor,
                        Path(row["source_path"]),
                        cfg.get("evaluation_device", "cpu"),
                    )
                    prediction = {
                        "manifest": manifest["identity"],
                        "release": release["identity"],
                        "checksum": row["file_checksum"],
                        "logits": logits,
                    }
                    prediction["identity"] = digest(prediction)
                    freeze_json(receipt, prediction)
                if (
                    len(logits) != len(release["labels"])
                    or not np.isfinite(logits).all()
                ):
                    raise ValueError("Invalid complete-roster logits")
                vectors.append(logits)
            predictions.append(
                {
                    "group": group,
                    "truth": assets[0]["truth"],
                    "logits": np.mean(vectors, axis=0).tolist(),
                }
            )
        except (ValueError, OSError, RuntimeError) as error:
            failures.append(
                {"group": group, "truth": assets[0]["truth"], "error": str(error)}
            )
    report = classification_report(predictions, release["labels"], failures)
    report.update(
        manifest_identity=manifest["identity"],
        release_identity=release["identity"],
        scope=manifest["scope"],
        limited=limit is not None,
        learning_allowed=False,
        candidate_count=len(release["labels"]),
        smoke_model=bool(release.get("smoke")),
        limited_training=bool(release.get("limited_experiment")),
        rows=predictions,
    )
    return freeze_json(folder / ("report_" + digest(groups)[:16] + ".json"), report)
