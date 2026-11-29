"""Cover every parent, adding distinct-parent positives and competing classes."""

from collections import Counter

import numpy as np


def parent_batches(groups, width, seed):
    if width < 4:
        raise ValueError("Contrastive parent batches require at least four groups")
    keys = sorted(groups)
    if len(keys) < 4:
        raise ValueError("At least four independent fitting groups are required")
    labels = {key: groups[key][0]["label_id"] for key in keys}
    rng = np.random.default_rng(seed)
    rank = list(rng.permutation(keys))
    remaining = set(keys)
    batches = []

    def choose(candidates):
        return next(
            (k for k in rank if k in candidates and k in remaining), None
        ) or next((k for k in rank if k in candidates), None)

    while remaining:
        anchor = choose(remaining)
        batch = [anchor]
        positive = choose(
            {k for k in keys if labels[k] == labels[anchor] and k != anchor}
        )
        if positive:
            batch.append(positive)
        other = choose({k for k in keys if labels[k] != labels[anchor]})
        if other:
            batch.append(other)
            positive = choose(
                {k for k in keys if labels[k] == labels[other] and k not in batch}
            )
            if positive:
                batch.append(positive)
        while len(batch) < min(width, len(keys)):
            batch.append(choose(set(keys) - set(batch)))
        remaining.difference_update(batch)
        batches.append(batch)
    counts = Counter(k for batch in batches for k in batch)
    return batches, counts
