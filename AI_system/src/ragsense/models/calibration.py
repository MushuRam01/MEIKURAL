"""Group-held calibration, empirical OOD gates and explicit limited-support states."""

import json
from collections import Counter

import numpy as np
from ragsense.common import file_hash, save_json
from ragsense.models.data import group_scores, load_development
from ragsense.models.head import Head
from ragsense.runtime import output


def false_known_threshold(values, maximum_rate):
    values = np.sort(np.asarray(values, dtype=np.float64))
    if not len(values) or not np.isfinite(values).all() or not 0 < maximum_rate < 1:
        raise ValueError("Invalid OOD threshold inputs")
    allowed = int(np.floor(maximum_rate * len(values)))
    return float(values[max(0, len(values) - allowed - 1)])


def fit(cfg, experiment):
    base = output(cfg, experiment)
    head = Head(base)
    if (base / "calibration.json").exists():
        old = json.loads((base / "calibration.json").read_text())
        if old["model_sha256"] != file_hash(base / "model.json"):
            raise ValueError("Calibration/model mismatch")
        if (
            old.get("decision_settings", head.manifest["configuration"]["decision"])
            != cfg["decision"]
        ):
            raise ValueError("Calibration settings changed; select a new version")
        return old
    X, rows, meta = load_development(cfg, experiment)
    known = group_scores(head.scores(X), rows, "calibration")
    labels = {c: i for i, c in enumerate(head.labels)}
    if not known:
        raise ValueError("No held-out known calibration groups")
    best = (float("inf"), 1.0)
    for temperature in np.geomspace(0.25, 8, 25):
        grouped = group_scores(head.scores(X, float(temperature)), rows, "calibration")
        nll = -np.mean(
            [
                np.log(max(float(r["scores"][labels[r["truth"]]]), 1e-12))
                for r in grouped
            ]
        )
        if (nll, float(temperature)) < best:
            best = (float(nll), float(temperature))
    temperature = best[1]
    scores = head.scores(X, temperature)
    known = group_scores(scores, rows, "calibration")
    ood = group_scores(scores, rows, "ood_calibration")
    similarity = head.nearest_centroid_similarity(X)
    similarity_groups = group_scores(similarity[:, None], rows, "calibration")
    distance_floor = float(
        np.quantile([r["scores"][0] for r in similarity_groups], 0.05)
    )
    threshold = (
        false_known_threshold(
            [r["scores"].max() for r in ood], cfg["decision"]["maximum_ood_false_known"]
        )
        if ood
        else 1.0
    )
    minimum = cfg["decision"]["minimum_calibration_groups"]
    result = {
        "status": "fitted_development"
        if len(known) >= minimum and len(ood) >= minimum
        else "insufficient_groups",
        "model_sha256": file_hash(base / "model.json"),
        "development_identity": meta["identity"],
        "temperature": temperature,
        "known_groups": len(known),
        "ood_groups": len(ood),
        "known_class_support": dict(Counter(r["truth"] for r in known)),
        "known_nll_after_temperature": best[0],
        "minimum_centroid_similarity": distance_floor,
        "minimum_top_score_exclusive": threshold,
        "ood_target_false_known_rate": cfg["decision"]["maximum_ood_false_known"],
        "ood_threshold_fit_false_known_rate": float(
            np.mean([r["scores"].max() > threshold for r in ood])
        )
        if ood
        else None,
        "known_threshold_fit_coverage": float(
            np.mean([r["scores"].max() > threshold for r in known])
        ),
        "confidence_is_probability": False,
        "decision_settings": cfg["decision"],
        "limitations": [
            "Calibration groups separate from epoch selection; no untouched calibration performance estimate",
            "OOD fit covers only designated calibration identities/domains",
            "Per-window threshold application and domain shift not independently validated",
            "Temperature-scaled scores are comparative; no universal unknown guarantee",
        ],
    }
    save_json(base / "calibration.json", result)
    return result


def load(path, model_path):
    calibration = json.loads(path.read_text())
    if calibration["model_sha256"] != file_hash(model_path):
        raise ValueError("Stale calibration")
    return calibration


def decide(scores, similarity, head, calibration, settings):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(head.labels),) or not np.isfinite(scores).all():
        raise ValueError("Invalid decision scores")
    order = np.argsort(-scores, kind="stable")
    label = head.labels[order[0]]
    top = float(scores[order[0]])
    support = head.manifest["class_parent_support"].get(label, 0)
    reason = []
    if calibration["status"] != "fitted_development":
        state = "unvalidated_candidate"
        reason.append("Insufficient independent calibration groups")
    elif (
        top <= calibration["minimum_top_score_exclusive"]
        or similarity < calibration["minimum_centroid_similarity"]
    ):
        state = "unmatched"
        reason.append("Does not pass development known-fit gates")
    elif (
        support < settings["minimum_class_parent_groups"]
        or calibration["known_class_support"].get(label, 0) < 2
    ):
        state = "unvalidated_candidate"
        reason.append("Predicted class has sparse reference/calibration support")
    elif (
        len(order) > 1 and top - float(scores[order[1]]) < settings["ambiguity_margin"]
    ):
        state = "ambiguous"
        reason.append("Leading model scores are close")
    else:
        state = "supported_model_hypothesis"
        reason.append(
            "Passes limited development gates; musical identity still a model hypothesis"
        )
    return {
        "state": state,
        "candidate": label,
        "top_score": top,
        "calibrated_confidence": None,
        "reasons": reason,
        "reference_parent_support": support,
        "centroid_similarity": float(similarity),
    }
