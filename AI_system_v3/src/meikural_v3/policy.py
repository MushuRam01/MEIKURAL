"""Separate policy fitting/audit and conservative version-bound acoustic decisions."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import beta, rankdata

from meikural_v3.common import digest, file_hash, freeze_json, output, verified_npz
from meikural_v3.data import Registry
from meikural_v3.evaluation import ensemble_scores
from meikural_v3.features import Features
from meikural_v3.training import load, role_groups, softmax
from meikural_v3.world import novelty_features


def novelty_score(row, references, detector):
    x = novelty_features(row, references)
    return float(
        expit(
            ((x - detector["mean"]) / detector["scale"]) @ detector["weight"]
            + detector["bias"]
        )
    )


def binary_metrics(truth, scores):
    y, s = np.asarray(truth, bool), np.asarray(scores, float)
    if len(y) != len(s) or not np.isfinite(s).all() or not y.any() or y.all():
        return {
            "auroc": None,
            "average_precision": None,
            "fpr_at_95_tpr": None,
            "reason": "Both known and unknown support are required",
        }
    positive, negative = int(y.sum()), int((~y).sum())
    auc = (rankdata(s)[y].sum() - positive * (positive + 1) / 2) / (positive * negative)
    order = np.argsort(-s, kind="stable")
    sy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = np.cumsum(sy)[ends]
    fp = np.cumsum(~sy)[ends]
    recall, precision = tp / positive, tp / (tp + fp)
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    return {
        "auroc": float(auc),
        "average_precision": float(ap),
        "fpr_at_95_tpr": float((fp / negative)[np.flatnonzero(recall >= 0.95)[0]]),
        "known_groups": negative,
        "unknown_groups": positive,
    }


def bounds(successes, total):
    successes, total = int(successes), int(total)
    return {
        "lower": float(beta.ppf(0.05, successes, total - successes + 1))
        if successes
        else 0.0,
        "upper": float(beta.ppf(0.95, successes + 1, total - successes))
        if successes < total
        else 1.0,
        "n": total,
    }


def acceptance_metrics(
    rows, labels, score_cutoff, novelty_cutoff, minimum_support, support
):
    known = [r for r in rows if r["truth"] in labels]
    unknown = [r for r in rows if r["truth"] not in labels]
    accepted, correct, false_unknown = 0, 0, 0
    for row in rows:
        probabilities = softmax(row["logits"])
        index = int(np.argmax(probabilities))
        prediction = labels[index]
        accept = (
            probabilities[index] >= score_cutoff
            and row["novelty"] <= novelty_cutoff
            and support.get(prediction, 0) >= minimum_support
        )
        accepted += accept
        correct += accept and prediction == row["truth"]
        false_unknown += accept and row["truth"] not in labels
    return {
        "accepted": int(accepted),
        "correct_accepted": int(correct),
        "accepted_precision": correct / accepted if accepted else None,
        "accepted_precision_bound": bounds(correct, accepted),
        "known_coverage": (accepted - false_unknown) / len(known) if known else 0.0,
        "unknown_false_accepts": int(false_unknown),
        "unknown_false_accept_bound": bounds(false_unknown, len(unknown)),
        "known_groups": len(known),
        "unknown_groups": len(unknown),
    }


def _resources(cfg, base=None):
    models, release = load(cfg, base, cfg.get("evaluation_device", "cpu"))
    folder = Path(base) if base else output(cfg) / "models"
    calibration = json.loads((folder / "calibration.json").read_text())
    memory = json.loads((folder / "memory.json").read_text())
    verified_npz(folder / "memory.npz", memory["payload_sha256"])
    detector_path = output(cfg) / "novelty/detector.json"
    meta = json.loads(detector_path.read_text())
    if any(
        x != release["identity"]
        for x in (
            calibration["release_identity"],
            memory["release_identity"],
            meta["target_release"],
        )
    ):
        raise ValueError("Policy dependencies belong to different releases")
    extractor = Features(cfg, Registry(cfg))
    if (
        meta["feature_protocol"] != extractor.protocol
        or release["feature_protocol"] != extractor.protocol
    ):
        raise ValueError("Policy feature protocol drift")
    detector = verified_npz(detector_path.with_suffix(".npz"), meta["payload_sha256"])
    identity = {
        "release": release["identity"],
        "calibration": digest(calibration),
        "memory": digest(memory),
        "detector": file_hash(detector_path),
    }
    return models, release, extractor, memory, detector, identity, calibration


def policy_rows(cfg, roles, resources):
    models, _release, extractor, memory, detector, _, calibration = resources
    registry = extractor.registry
    result = []
    for role in roles:
        for group, assets in role_groups(registry, role).items():
            rows = ensemble_scores(
                models, extractor, {group: assets}, cfg.get("evaluation_device", "cpu")
            )
            for row in rows:
                references = [r for r in memory["rows"] if r["group"] != group]
                if not references:
                    raise ValueError("No independent policy reference parents")
                row["novelty"] = novelty_score(row, references, detector)
                row["logits"] = (
                    np.asarray(row["logits"]) / calibration["temperature"]
                ).tolist()
                result.append(row)
    return result


def fit_policy(cfg):
    resources = _resources(cfg)
    _, release, extractor, _, _, identity, _ = resources
    rows = policy_rows(cfg, ("policy_validation", "unknown_policy"), resources)
    known = [r for r in rows if r["truth"] in release["labels"]]
    unknown = [r for r in rows if r["truth"] not in release["labels"]]
    if not known or not unknown:
        raise ValueError("Separate known/unknown policy groups are required")
    support = extractor.registry.summary()["training_parent_support"]
    target = cfg["release_targets"]
    choices = []
    for confidence in np.unique(
        np.r_[0.0, 1.0, [max(softmax(r["logits"])) for r in rows]]
    ):
        for novelty in np.unique(np.r_[0.0, 1.0, [r["novelty"] for r in rows]]):
            metrics = acceptance_metrics(
                rows,
                release["labels"],
                confidence,
                novelty,
                cfg["open_world"]["known_minimum_training_groups"],
                support,
            )
            if (
                metrics["accepted"]
                and metrics["accepted_precision"]
                >= target["accepted_precision_lower_bound"]
                and metrics["unknown_false_accepts"] / len(unknown)
                <= target["unknown_false_accept_upper_bound"]
            ):
                choices.append(
                    (metrics["known_coverage"], confidence, novelty, metrics)
                )
    chosen = (
        max(choices, key=lambda x: (x[0], x[1], -x[2]))
        if choices
        else (0.0, 1.000001, 0.0, {})
    )
    policy = {
        "identity": identity,
        "score_cutoff": float(chosen[1]),
        "novelty_cutoff": float(chosen[2]),
        "minimum_support": cfg["open_world"]["known_minimum_training_groups"],
        "fit_groups": sorted(r["group"] for r in rows),
        "selection_metrics": chosen[3],
        "acceptance_enabled": False,
        "scope": "Policy selected on separate development groups; requires frozen independent audit",
    }
    return freeze_json(output(cfg) / "models/policy.json", policy)


def evaluate_open_world(cfg, audit=False):
    resources = _resources(cfg)
    _, release, extractor, _, _, identity, _ = resources
    policy = json.loads((output(cfg) / "models/policy.json").read_text())
    if policy["identity"] != identity:
        raise ValueError("Policy dependency drift")
    roles = (
        ("release_audit", "unknown_audit")
        if audit
        else ("policy_validation", "unknown_policy")
    )
    rows = policy_rows(cfg, roles, resources)
    if audit and set(policy["fit_groups"]) & {r["group"] for r in rows}:
        raise ValueError("Policy fitting groups entered its audit")
    metrics = acceptance_metrics(
        rows,
        release["labels"],
        policy["score_cutoff"],
        policy["novelty_cutoff"],
        policy["minimum_support"],
        extractor.registry.summary()["training_parent_support"],
    )
    target = cfg["release_targets"]
    enabled = (
        audit
        and metrics["accepted"] >= target["minimum_accepted_audit_groups"]
        and metrics["accepted_precision_bound"]["lower"]
        >= target["accepted_precision_lower_bound"]
        and metrics["unknown_false_accept_bound"]["upper"]
        <= target["unknown_false_accept_upper_bound"]
        and metrics["known_coverage"] >= target["known_coverage"]
    )
    report = {
        "identity": identity,
        "policy_sha256": file_hash(output(cfg) / "models/policy.json"),
        "roles": roles,
        "metrics": metrics,
        "ranking_metrics": binary_metrics(
            [r["truth"] not in release["labels"] for r in rows],
            [r["novelty"] for r in rows],
        ),
        "acceptance_enabled": bool(enabled),
        "rows": rows,
        "scope": "Sparse exploratory development audit; unknown identities may overlap policy roles, but never fitting",
    }
    return freeze_json(
        output(cfg)
        / ("models/policy_audit.json" if audit else "models/policy_validation.json"),
        report,
    )


def decision(ranking, novelty, policy=None, audit=None):
    result = {
        "state": "known_candidate_unvalidated",
        "accepted_identity": None,
        "calibrated_confidence": None,
        "calibration_scope": None,
        "reasons": ["Independent acceptance audit unavailable or insufficient"],
    }
    if not ranking:
        result.update(state="insufficient_evidence")
        return result
    if policy is None or novelty is None:
        return result
    if novelty > policy["novelty_cutoff"]:
        result.update(
            state="unfamiliar_candidate",
            reasons=[
                "Novelty exceeds the development policy; this is not a new-raag claim"
            ],
        )
    elif (
        audit
        and audit["acceptance_enabled"]
        and ranking[0]["comparative_score"] >= policy["score_cutoff"]
        and ranking[0]["training_parent_groups"] >= policy["minimum_support"]
    ):
        result.update(
            state="supported_known",
            accepted_identity=ranking[0]["concept_id"],
            calibration_scope="versioned_development_policy_audit",
            reasons=["Passed the version-bound policy and audited acceptance gates"],
        )
    return result
