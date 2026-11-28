"""Read a bounded real-audio interval using the same arithmetic-mean decoder."""

import numpy as np
from ragsense.audio.stream import blocks


def segment(path, start_s, end_s, sample_rate):
    if (
        not np.isfinite(start_s + end_s)
        or start_s < 0
        or end_s <= start_s
        or sample_rate <= 0
    ):
        raise ValueError("Invalid audio interval")
    first = round(start_s * sample_rate)
    last = round(end_s * sample_rate)
    position = 0
    parts = []
    stream = blocks(path, sample_rate)
    try:
        for data in stream:
            lo = max(0, first - position)
            hi = min(len(data), last - position)
            if hi > lo:
                parts.append(data[lo:hi])
            position += len(data)
            if position >= last:
                break
    finally:
        stream.close()
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
