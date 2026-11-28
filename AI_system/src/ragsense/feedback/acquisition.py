"""Inspectable review policy, not pseudo-label learning."""

import json

import numpy as np
from ragsense.common import ROOT


def suggest(cfg, limit=10):
    choices = []
    seen = set()
    for path in sorted((ROOT / cfg["output_root"] / "analyses").glob("*.json")):
        r = json.loads(path.read_text())
        identity = r["input_identity"]
        if (
            identity["protected"]
            or identity["learning_eligibility"] == "existing_training_source"
            or not r["ranking"]
        ):
            continue
        scores = np.array([x["score"] for x in r["ranking"]])
        entropy = float(
            -np.sum(scores * np.log(np.maximum(scores, 1e-12)))
            / np.log(max(2, len(scores)))
        )
        similarities = [
            w["decision"]["centroid_similarity"]
            for w in r["windows"]
            if w.get("decision")
        ]
        novelty = max(0.0, 1 - float(np.mean(similarities))) if similarities else 1.0
        support = r["decision"].get("reference_parent_support", 0)
        quality = r["usable_windows"] / max(
            1, r["usable_windows"] + r["failed_windows"]
        )
        score = quality * (0.45 * entropy + 0.35 * novelty + 0.2 / np.sqrt(1 + support))
        choices.append(
            {
                "analysis_id": r["id"],
                "path": r["audio_path"],
                "priority": score,
                "entropy": entropy,
                "novelty": novelty,
                "quality_coverage": quality,
                "evidence_group": identity["evidence_group"],
                "request": "Review identity/interval; duplicate admission still required",
                "policy_status": "Heuristic acquisition; annotation-efficiency benefit not yet benchmarked",
            }
        )
    result = []
    for row in sorted(choices, key=lambda r: -r["priority"]):
        if row["evidence_group"] in seen:
            continue
        seen.add(row["evidence_group"])
        result.append(row)
        if len(result) >= limit:
            break
    return result
