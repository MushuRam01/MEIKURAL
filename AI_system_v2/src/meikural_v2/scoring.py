"""One overlap-aware aggregation policy for selection, calibration and inference."""

from collections import defaultdict
from itertools import pairwise

import numpy as np


def duration_weights(starts, ends):
    starts = np.asarray(starts, dtype=float)
    ends = np.asarray(ends, dtype=float)
    if (
        starts.shape != ends.shape
        or starts.ndim != 1
        or not np.isfinite(starts).all()
        or not np.isfinite(ends).all()
        or (ends <= starts).any()
    ):
        raise ValueError("Invalid real window intervals")
    boundaries = sorted(set(starts.tolist() + ends.tolist()))
    weights = np.zeros(len(starts))
    for lo, hi in pairwise(boundaries):
        covered = (starts <= lo) & (ends >= hi)
        if covered.any():
            weights[covered] += (hi - lo) / covered.sum()
    return weights


def group_scores(scores, rows, role):
    assets = defaultdict(list)
    for i, row in enumerate(rows):
        if row["role"] == role:
            assets[row["inventory_id"]].append(i)
    groups = defaultdict(list)
    for indices in assets.values():
        selected = [rows[i] for i in indices]
        weights = duration_weights(
            [r["start_s"] for r in selected], [r["end_s"] for r in selected]
        )
        score = np.average(np.asarray(scores)[indices], axis=0, weights=weights)
        r = selected[0]
        groups[r["evidence_group"]].append((score, r["label_id"]))
    result = []
    for group, values in sorted(groups.items()):
        if len({v[1] for v in values}) != 1:
            raise ValueError("Conflicting group labels")
        result.append(
            {
                "evidence_group": group,
                "truth": values[0][1],
                "scores": np.mean([v[0] for v in values], axis=0),
            }
        )
    return result


def wilson_lower(correct, total):
    if total <= 0:
        return 0.0
    z = 1.96
    p = correct / total
    return float(
        (
            p
            + z * z / (2 * total)
            - z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        )
        / (1 + z * z / total)
    )
