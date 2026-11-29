"""Reviewed-only task metrics and annotation worklists; no generated gold labels."""

from collections import defaultdict

import numpy as np
import torch

from meikural_v3.annotations import load_annotations
from meikural_v3.common import freeze_json, output
from meikural_v3.data import Registry
from meikural_v3.features import Features
from meikural_v3.training import load

RHYTHM = ["beat", "sam", "pulse", "log_tempo", "log_density", "tempo_valid"]
QUALITY = [
    "voicing_reliability",
    "tonic_consistency",
    "lead_dominance",
    "decode_quality",
    "coverage",
]


def event_f1(predicted, reference, tolerance=3.0):
    available = sorted(reference)
    hits = 0
    for point in sorted(predicted):
        candidates = [
            i for i, value in enumerate(available) if abs(point - value) <= tolerance
        ]
        if candidates:
            available.pop(candidates[0])
            hits += 1
    return {
        "matched": hits,
        "predicted": len(predicted),
        "reference": len(reference),
        "f1": 2 * hits / (len(predicted) + len(reference))
        if len(predicted) + len(reference)
        else None,
    }


def annotation_worklist(cfg):
    registry = Registry(cfg)
    rows = []
    for row in registry.rows:
        if row["role"] not in ("fit", "selection"):
            continue
        rows.append(
            {
                "inventory_id": row["inventory_id"],
                "role": row["role"],
                "parent": row["evidence_group"],
                "duration_s": registry.catalog.records[row["inventory_id"]][
                    "duration_seconds"
                ],
                "required": [
                    "independent reviewer",
                    "start_s/end_s",
                    "kind and label",
                    "numeric value for non-section tasks",
                ],
                "reviewed": False,
            }
        )
    result = {
        "registry_identity": registry.identity,
        "status": "review_worklist_not_training_targets",
        "allowed_sections": cfg["perception"]["section_labels"],
        "allowed_roles": cfg["perception"]["role_labels"],
        "entries": [],
        "worklist": rows,
        "instruction": "Create independently reviewed entries. Empty/missing targets stay unavailable; automatic Saraga pitch/tonic is not gold.",
    }
    return freeze_json(output(cfg) / "annotations/worklist.json", result)


def evaluate_tasks(cfg, role="selection"):
    if role not in ("selection", "release_audit"):
        raise ValueError(
            "Task evaluation uses disjoint selection or release-audit parents"
        )
    registry = Registry(cfg)
    annotations = load_annotations(cfg, registry)
    if not annotations:
        return freeze_json(
            output(cfg) / "tasks/unavailable.json",
            {
                "status": "unavailable",
                "reason": "Independent reviewed task manifest not supplied",
                "accuracy_claim": False,
            },
        )
    device = cfg.get("evaluation_device", "cpu")
    models, release = load(cfg, device=device)
    extractor = Features(cfg, registry)
    confusion = np.zeros((len(cfg["perception"]["section_labels"]),) * 2, int)
    binaries, errors, support, events = (
        defaultdict(lambda: np.zeros(3, int)),
        defaultdict(list),
        defaultdict(set),
        defaultdict(lambda: [[], []]),
    )
    polarity = defaultdict(set)
    for identifier, targets in annotations.items():
        row = registry.by_id[identifier]
        if row["role"] != role:
            continue
        windows, meta = extractor.load(
            extractor.receipt_path(row["file_checksum"]), device
        )
        with torch.inference_mode():
            outputs = [model(windows) for model in models]
        times = outputs[0]["time_s"].cpu().numpy()
        fields = {
            key: torch.stack([o[key].float() for o in outputs]).mean(0).cpu().numpy()
            for key in (
                "section_logits",
                "role_logits",
                "boundary_logits",
                "rhythm",
                "quality",
            )
        }
        seen = {}
        boundary_coverage = {
            label: np.zeros(len(times), bool) for label in ("phrase", "section")
        }
        for target in targets:
            if target["end_s"] > meta["duration_s"] + 0.001:
                raise ValueError("Reviewed task interval exceeds source duration")
            mask = (times >= target["start_s"]) & (times < target["end_s"])
            indices = np.flatnonzero(mask)
            kind, label = target["kind"], target["label"]
            truth = (
                cfg["perception"]["section_labels"].index(label)
                if kind == "section"
                else float(target["value"])
            )
            fresh = []
            for index in indices:
                key = (kind, "section" if kind == "section" else label, int(index))
                if key in seen and seen[key] != truth:
                    raise ValueError("Contradictory reviewed task targets")
                if key not in seen:
                    fresh.append(index)
                seen[key] = truth
            indices = np.asarray(fresh, int)
            if not len(indices):
                continue
            support[kind + ":" + label].add(row["evidence_group"])
            if kind == "section":
                predicted = fields["section_logits"][indices].argmax(-1)
                np.add.at(confusion, (np.full(len(indices), int(truth)), predicted), 1)
                continue
            names = (
                cfg["perception"]["role_labels"]
                if kind == "role"
                else ["phrase", "section"]
                if kind == "boundary"
                else RHYTHM
                if kind == "rhythm"
                else QUALITY
            )
            field = (
                "role_logits"
                if kind == "role"
                else "boundary_logits"
                if kind == "boundary"
                else kind
            )
            values = fields[field][indices, names.index(label)]
            key = kind + ":" + label
            if kind == "quality" or (
                kind == "rhythm" and label in ("log_tempo", "log_density")
            ):
                if kind == "quality":
                    from scipy.special import expit

                    values = expit(values)
                errors[key].extend(np.abs(values - truth).tolist())
            else:
                predicted, expected = values > 0, truth >= 0.5
                binaries[key] += [
                    int(predicted.sum()) if expected else 0,
                    int(predicted.sum()) if not expected else 0,
                    int((~predicted).sum()) if expected else 0,
                ]
                polarity[(key, expected)].add(row["evidence_group"])
                if kind == "boundary":
                    boundary_coverage[label][indices] = True
                    if expected:
                        events[identifier + ":" + label][1].append(
                            (target["start_s"] + target["end_s"]) / 2
                        )
        for label, coverage in boundary_coverage.items():
            if not coverage.any():
                continue
            active_times = times[
                coverage
                & (fields["boundary_logits"][:, ["phrase", "section"].index(label)] > 0)
            ]
            starts = (
                np.r_[True, np.diff(active_times) > 0.06]
                if len(active_times)
                else np.empty(0, bool)
            )
            events[identifier + ":" + label][0] = active_times[starts].tolist()
    recalls = [
        confusion[i, i] / total for i, total in enumerate(confusion.sum(1)) if total
    ]
    report = {
        "status": "reviewed_development_metrics",
        "release_identity": release["identity"],
        "role": role,
        "section_confusion": confusion.tolist(),
        "section_macro_recall": float(np.mean(recalls)) if recalls else None,
        "binary_f1": {
            key: {
                "tp": int(v[0]),
                "fp": int(v[1]),
                "fn": int(v[2]),
                "f1": float(2 * v[0] / (2 * v[0] + v[1] + v[2])) if v.sum() else None,
            }
            for key, v in binaries.items()
        },
        "mae": {key: float(np.mean(v)) for key, v in errors.items()},
        "parent_support": {key: len(v) for key, v in support.items()},
        "boundary_events_3s": {key: event_f1(*value) for key, value in events.items()},
        "named_roles_validated": {
            label: bool(
                role == "release_audit"
                and len(polarity[("role:" + label, True)]) >= 2
                and len(polarity[("role:" + label, False)]) >= 2
                and (
                    2
                    * binaries["role:" + label][0]
                    / max(
                        1,
                        2 * binaries["role:" + label][0]
                        + binaries["role:" + label][1]
                        + binaries["role:" + label][2],
                    )
                )
                >= cfg["release_targets"]["reviewed_role_macro_f1"]
            )
            for label in ("theka", "lehra")
        },
        "annotation_sha256": cfg["reviewed_annotations_sha256"],
        "limitation": "Reviewed selection development only; missing labels are excluded, not negatives; no independent release certification",
    }
    return freeze_json(
        output(cfg)
        / (
            "models/task_audit.json"
            if role == "release_audit"
            else "models/task_validation.json"
        ),
        report,
    )
