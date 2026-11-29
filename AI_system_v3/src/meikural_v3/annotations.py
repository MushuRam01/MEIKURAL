"""Optional independently reviewed task labels; absent annotation never means negative."""

import json
import math
from collections import defaultdict

import torch
from torch.nn import functional as F

from meikural_v3.common import ROOT, file_hash


def load_annotations(cfg, registry):
    grouped = defaultdict(list)
    if cfg["reviewed_annotations"] is None:
        return grouped
    path = ROOT / cfg["reviewed_annotations"]
    if file_hash(path) != cfg.get("reviewed_annotations_sha256"):
        raise ValueError("Pin the reviewed annotation checksum in a new runtime config")
    document = json.loads(path.read_text())
    if document["registry_identity"] != registry.identity:
        raise ValueError("Reviewed annotations belong to a different registry")
    for row in document["entries"]:
        source = registry.by_id.get(row["inventory_id"])
        if not source or source["role"] not in ("fit", "selection", "release_audit"):
            raise ValueError("Task annotations cannot reclassify protected data")
        if (
            row.get("reviewed") is not True
            or not str(row.get("reviewer", "")).strip()
            or row.get("reference_type") != "independent_human"
        ):
            raise ValueError("Independent human review provenance required")
        if row["kind"] not in ("section", "role", "boundary", "rhythm", "quality"):
            raise ValueError("Unsupported task")
        if not 0 <= row["start_s"] < row["end_s"]:
            raise ValueError("Invalid reviewed interval")
        if not math.isfinite(row["end_s"]):
            raise ValueError("Finite reviewed timing required")
        labels = (
            cfg["perception"]["section_labels"]
            if row["kind"] == "section"
            else cfg["perception"]["role_labels"]
            if row["kind"] == "role"
            else ["phrase", "section"]
            if row["kind"] == "boundary"
            else ["beat", "sam", "pulse", "log_tempo", "log_density", "tempo_valid"]
            if row["kind"] == "rhythm"
            else [
                "voicing_reliability",
                "tonic_consistency",
                "lead_dominance",
                "decode_quality",
                "coverage",
            ]
        )
        if row["label"] not in labels:
            raise ValueError("Unknown reviewed task label")
        if row["kind"] != "section":
            if not math.isfinite(float(row["value"])):
                raise ValueError("Finite reviewed target required")
            if (
                row["label"] not in ("log_tempo", "log_density")
                and not 0 <= float(row["value"]) <= 1
            ):
                raise ValueError("Binary/quality targets must lie in [0,1]")
        grouped[row["inventory_id"]].append(row)
    return grouped


def task_loss(predictions, annotations, cfg):
    values = []
    rhythm = ["beat", "sam", "pulse", "log_tempo", "log_density", "tempo_valid"]
    quality = [
        "voicing_reliability",
        "tonic_consistency",
        "lead_dominance",
        "decode_quality",
        "coverage",
    ]
    for row, output in predictions.get("assets", []):
        for target in annotations.get(row["inventory_id"], []):
            t = output["time_s"]
            if target["end_s"] > float(t[-1]) + 0.06:
                raise ValueError("Reviewed interval exceeds usable source evidence")
            mask = (t >= target["start_s"]) & (t < target["end_s"])
            if not mask.any():
                continue
            kind, label = target["kind"], target["label"]
            if kind == "section":
                index = cfg["perception"]["section_labels"].index(label)
                truth = torch.full(
                    (int(mask.sum()),), index, device=t.device, dtype=torch.long
                )
                loss = F.cross_entropy(output["section_logits"][mask].float(), truth)
                weight = cfg["training"]["loss_weights"]["section"]
            else:
                labels = (
                    cfg["perception"]["role_labels"]
                    if kind == "role"
                    else ["phrase", "section"]
                    if kind == "boundary"
                    else rhythm
                    if kind == "rhythm"
                    else quality
                )
                index = labels.index(label)
                field = (
                    "role_logits"
                    if kind == "role"
                    else "boundary_logits"
                    if kind == "boundary"
                    else kind
                )
                z = output[field][mask, index].float()
                truth = torch.full_like(z, float(target["value"]))
                if kind == "rhythm" and label in ("log_tempo", "log_density"):
                    loss = F.huber_loss(z, truth)
                else:
                    if not 0 <= float(target["value"]) <= 1:
                        raise ValueError("Binary/quality annotations must lie in [0,1]")
                    loss = F.binary_cross_entropy_with_logits(z, truth)
                weight = (
                    cfg["training"]["quality_loss_weight_when_reviewed"]
                    if kind == "quality"
                    else cfg["training"]["loss_weights"][
                        "roles" if kind == "role" else kind
                    ]
                )
            values.append(loss * weight)
    return torch.stack(values).mean() if values else predictions["logits"].sum() * 0


def task_support(annotations, registry):
    groups = defaultdict(set)
    for identifier, targets in annotations.items():
        row = registry.by_id[identifier]
        if row["role"] == "fit":
            for target in targets:
                groups[target["kind"]].add(row["evidence_group"])
    labels = defaultdict(set)
    positives, negatives = defaultdict(set), defaultdict(set)
    for identifier, targets in annotations.items():
        source = registry.by_id[identifier]
        if source["role"] != "fit":
            continue
        for target in targets:
            if target["kind"] == "section":
                labels[target["label"]].add(source["evidence_group"])
            if target["kind"] == "role":
                pool = positives if target["value"] >= 0.5 else negatives
                pool[target["label"]].add(source["evidence_group"])
    section_labels = sorted(
        label for label, parents in labels.items() if len(parents) >= 2
    )
    role_labels = sorted(
        label
        for label, parents in positives.items()
        if len(parents) >= 2 and len(negatives[label]) >= 2
    )
    return {
        "sections": len(section_labels) >= 2,
        "roles": bool(role_labels),
        "trained_section_labels": section_labels,
        "trained_role_labels": role_labels,
        "rhythm": len(groups["rhythm"]) >= 2,
        "quality": len(groups["quality"]) >= 2,
        "learned_boundaries": False,
        "named_roles_validated": False,
    }
