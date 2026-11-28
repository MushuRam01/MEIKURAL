"""Overlap-correct timeline and explicit duration-constrained decoding, not learned grammar."""

import itertools

import numpy as np


def timeline(windows, classes, step_seconds, minimum_duration, switch_penalty):
    if step_seconds <= 0 or minimum_duration <= 0 or switch_penalty < 0:
        raise ValueError("Invalid temporal settings")
    if not windows:
        return []
    end = max(w["end_s"] for w in windows)
    edges = np.unique(np.r_[np.arange(0, end, step_seconds), end])
    rows = []
    for a, b in itertools.pairwise(edges):
        covering = [
            w
            for w in windows
            if w.get("scores") is not None and min(b, w["end_s"]) > max(a, w["start_s"])
        ]
        if not covering:
            rows.append(
                {
                    "start_s": float(a),
                    "end_s": float(b),
                    "scores": None,
                    "state": "insufficient_audio",
                    "supporting_windows": 0,
                }
            )
            continue
        weights = [min(b, w["end_s"]) - max(a, w["start_s"]) for w in covering]
        values = np.average(
            np.asarray([w["scores"] for w in covering]), axis=0, weights=weights
        )
        rows.append(
            {
                "start_s": float(a),
                "end_s": float(b),
                "scores": values.tolist(),
                "state": "candidate",
                "supporting_windows": len(covering),
                "static_label": classes[int(values.argmax())],
            }
        )
    # Decode separately across missing observations; don't bridge silence/failure gaps.
    start = 0
    while start < len(rows):
        if rows[start]["scores"] is None:
            start += 1
            continue
        stop = start
        while stop < len(rows) and rows[stop]["scores"] is not None:
            stop += 1
        values = np.array([r["scores"] for r in rows[start:stop]])
        dwell = max(1, int(np.ceil(minimum_duration / step_seconds)))
        labels = duration_decode(values, dwell, switch_penalty)
        for row, label in zip(rows[start:stop], labels, strict=True):
            row["temporal_label"] = classes[label]
        start = stop
    return rows


def duration_decode(scores, dwell, penalty):
    if (
        scores.ndim != 2
        or len(scores) == 0
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or dwell < 1
    ):
        raise ValueError("Invalid temporal observations")
    n, c = scores.shape
    state = np.full((c, dwell), -np.inf)
    state[:, 0] = np.log(np.maximum(scores[0], 1e-12))
    backs = []
    for t in range(1, n):
        nxt = np.full_like(state, -np.inf)
        back = np.full((c, dwell), -1, dtype=int)
        for label in range(c):
            for age in range(dwell):
                target = min(age + 1, dwell - 1)
                v = state[label, age]
                if v > nxt[label, target]:
                    nxt[label, target] = v
                    back[label, target] = label * dwell + age
            previous = state[:, dwell - 1] - penalty
            previous = previous.copy()
            previous[label] = -np.inf
            other = int(previous.argmax())
            if previous[other] > nxt[label, 0]:
                nxt[label, 0] = previous[other]
                back[label, 0] = other * dwell + dwell - 1
        state = nxt + np.log(np.maximum(scores[t], 1e-12))[:, None]
        backs.append(back)
    flat = int(state.argmax())
    path = [flat // dwell]
    for back in reversed(backs):
        flat = int(back.flat[flat])
        path.append(flat // dwell)
    return list(reversed(path))
