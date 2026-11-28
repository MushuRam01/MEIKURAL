"""Uncertainty and class diversity suggest review; they never supply training labels."""

import numpy as np


def suggestions(results, limit=5):
    eligible = []
    seen = set()
    for result in results:
        if (
            result["protected_for_learning"]
            or not result["ranking"]
            or result["file_checksum"] in seen
        ):
            continue
        seen.add(result["file_checksum"])
        p = np.asarray([r["score"] for r in result["ranking"]], float)
        entropy = float(
            -np.sum(p * np.log(np.maximum(p, 1e-12))) / max(np.log(len(p)), 1)
        )
        margin = float(p[0] - p[1]) if len(p) > 1 else 1.0
        window_names = [r["top_raag"] for r in result["windows"]]
        disagreement = (
            1
            - max(window_names.count(n) for n in set(window_names)) / len(window_names)
            if window_names
            else 0
        )
        eligible.append(
            {
                "id": result["id"],
                "audio": result["audio_path"].split("/")[-1],
                "label": result["ranking"][0]["label_id"],
                "priority": entropy + disagreement + (1 - margin),
                "reason": f"Entropy {entropy:.2f}; window disagreement {disagreement:.2f}; needs duplicate screen",
            }
        )
    ranked = sorted(eligible, key=lambda r: (-r["priority"], r["id"]))
    selected = []
    labels = set()
    for r in ranked:
        if r["label"] not in labels:
            selected.append(r)
            labels.add(r["label"])
        if len(selected) == limit:
            return selected
    selected.extend(r for r in ranked if r not in selected)
    return selected[:limit]
