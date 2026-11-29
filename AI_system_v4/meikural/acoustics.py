"""Measured acoustic proxies and bounded contour alignment; no musical-role labels."""

import itertools

import librosa
import numpy as np
from scipy import signal

from meikural.common import config
from meikural.preprocessing import load_payload


def pitch(registry, pid, start, end):
    registry.interval(pid, start, end)
    receipt, folder = registry.receipt(pid)
    data = load_payload(folder / "contour.npz", receipt["files"]["contour.npz"])
    keep = (data["time_s"] >= start) & (data["time_s"] < end)
    return {
        k: data[k][keep]
        for k in ("time_s", "pitch_hz", "confidence", "voiced", "cents", "block_id")
    }, receipt


def summary(track):
    valid = track["voiced"]
    n = len(valid)
    return {
        "frames": n,
        "voiced_proxy_fraction": float(valid.mean()) if n else 0,
        "pitch_median_hz": float(np.median(track["pitch_hz"][valid]))
        if valid.any()
        else None,
        "median_raw_confidence": float(np.median(track["confidence"][valid]))
        if valid.any()
        else None,
        "warning": "Predominant melody/voicing proxy; not verified vocals or musical purity",
    }


def direction(track):
    valid = track["voiced"] & np.isfinite(track["cents"])
    adj = (
        valid[1:]
        & valid[:-1]
        & (np.diff(track["block_id"]) == 0)
        & (np.diff(track["time_s"]) < 0.02)
    )
    delta = np.diff(track["cents"])[adj]
    return {
        "ascending_fraction": float(
            np.mean(delta > config()["tools"]["movement_cents"])
        )
        if len(delta)
        else None,
        "descending_fraction": float(
            np.mean(delta < -config()["tools"]["movement_cents"])
        )
        if len(delta)
        else None,
        "stationary_fraction": float(
            np.mean(np.abs(delta) <= config()["tools"]["movement_cents"])
        )
        if len(delta)
        else None,
        "adjacent_observations": len(delta),
        "threshold_cents": config()["tools"]["movement_cents"],
    }


def events(registry, pid, start, end):
    registry.interval(pid, start, end)
    receipt, folder = registry.receipt(pid)
    data = load_payload(folder / "contour.npz", receipt["files"]["contour.npz"])
    keep = (data["event_start_s"] >= start) & (data["event_end_s"] <= end)
    return [
        {
            "start_seconds": float(a),
            "end_seconds": float(b),
            "cents": float(c),
            "semitone_candidate": int(note),
            "pitch_class": int(note % 12),
            "status": "unreviewed_stable_note_candidate",
        }
        for a, b, c, note in zip(
            data["event_start_s"][keep],
            data["event_end_s"][keep],
            data["event_cents"][keep],
            data["event_note"][keep],
        )
    ]


def phrases(track, start, end):
    settings = config()["tools"]
    voiced = track["voiced"] & np.isfinite(track["cents"])
    times = track["time_s"]
    boundaries = [start]
    for i in range(1, len(times)):
        if (
            (
                voiced[i] != voiced[i - 1]
                and times[i] - boundaries[-1] >= settings["phrase_min_seconds"]
            )
            or (
                voiced[i]
                and voiced[i - 1]
                and abs(track["cents"][i] - track["cents"][i - 1])
                > settings["phrase_change_cents"]
                and times[i] - boundaries[-1] >= settings["phrase_min_seconds"]
            )
            or times[i] - boundaries[-1] >= settings["phrase_max_seconds"]
        ):
            boundaries.append(float(times[i]))
    boundaries.append(end)
    return [
        {"start_seconds": a, "end_seconds": b, "status": "heuristic_phrase_candidate"}
        for a, b in itertools.pairwise(boundaries)
        if settings["phrase_min_seconds"] <= b - a <= settings["phrase_max_seconds"]
    ][:30]


def contour_grid(track, start, end):
    target = np.arange(start, end, 0.05)
    values = np.full(len(target), np.nan)
    if len(track["time_s"]) < 2:
        return target, values
    times = track["time_s"]
    indices = np.clip(
        np.searchsorted(times, target, side="right") - 1, 0, len(times) - 2
    )
    right = indices + 1
    valid = (
        (target >= times[indices])
        & (target <= times[right])
        & track["voiced"][indices]
        & track["voiced"][right]
        & (track["block_id"][indices] == track["block_id"][right])
        & (times[right] - times[indices] < 0.02)
        & np.isfinite(track["cents"][indices])
        & np.isfinite(track["cents"][right])
    )
    values[valid] = np.interp(target[valid], times, track["cents"])
    return target, values


def dtw(a, b, band=None):
    """Absolute-cent cost, constrained path, gaps never filled with zero pitch."""
    settings = config()["tools"]
    band = settings["dtw_band"] if band is None else band
    minimum = round(settings["dtw_min_run_seconds"] * 20)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    coverage = [
        float(np.isfinite(a).mean()) if len(a) else 0,
        float(np.isfinite(b).mean()) if len(b) else 0,
    ]
    if (
        min(coverage) < settings["dtw_min_coverage"]
        or min(np.isfinite(a).sum(), np.isfinite(b).sum()) < minimum
    ):
        return {"status": "insufficient_evidence", "coverage": coverage}

    # Missing cells are impassable: compare longest continuous valid runs, disclose retained coverage.
    def longest(x):
        valid = np.isfinite(x)
        edge = np.diff(np.r_[False, valid, False].astype(int))
        runs = list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))
        lo, hi = max(runs, key=lambda p: p[1] - p[0])
        return x[lo:hi]

    aa, bb = longest(a), longest(b)
    if min(len(aa), len(bb)) < minimum:
        return {
            "status": "insufficient_evidence",
            "coverage": coverage,
            "reason": "No sufficiently long continuous voiced runs",
        }
    width = max(abs(len(aa) - len(bb)), round(max(len(aa), len(bb)) * band))
    previous = np.full(len(bb) + 1, np.inf)
    previous[0] = 0
    lengths = np.zeros(len(bb) + 1, int)
    for i, value in enumerate(aa, 1):
        current = np.full(len(bb) + 1, np.inf)
        counts = np.zeros(len(bb) + 1, int)
        for j in range(max(1, i - width), min(len(bb), i + width) + 1):
            candidates = [previous[j], current[j - 1], previous[j - 1]]
            which = int(np.argmin(candidates))
            current[j] = candidates[which] + abs(value - bb[j - 1])
            counts[j] = [lengths[j], counts[j - 1], lengths[j - 1]][which] + 1
        previous, lengths = current, counts
    if not np.isfinite(previous[-1]):
        return {"status": "insufficient_evidence", "coverage": coverage}
    return {
        "status": "ok",
        "mean_absolute_cents_cost": float(previous[-1] / max(lengths[-1], 1)),
        "matched_path_steps": int(lengths[-1]),
        "coverage": coverage,
        "continuous_run_frames": [len(aa), len(bb)],
        "warping_band_fraction": band,
        "interpretation": "Contour distance, not evidence of identical raag",
    }


def rhythm(audio, sr):
    harmonic, percussive = librosa.effects.hpss(audio)
    onset = librosa.onset.onset_strength(y=percussive, sr=sr, hop_length=512)
    centred = onset - onset.mean() if len(onset) else onset
    corr = (
        signal.fftconvolve(centred, centred[::-1], mode="full")[len(centred) - 1 :]
        if len(centred)
        else np.empty(0)
    )
    lo = max(1, round(60 * sr / (config()["tools"]["tempo_max_bpm"] * 512)))
    hi = min(len(corr), round(60 * sr / (config()["tools"]["tempo_min_bpm"] * 512)))
    peaks = signal.find_peaks(corr[lo:hi])[0] + lo if hi > lo else np.empty(0, int)
    peaks = sorted(peaks, key=lambda i: -corr[i])[:5]
    candidates = [
        {
            "bpm": float(60 * sr / (i * 512)),
            "period_seconds": float(i * 512 / sr),
            "relative_autocorrelation": float(corr[i] / max(corr[0], 1e-12)),
        }
        for i in peaks
        if corr[i] > 0
    ]
    return {
        "percussive_energy_fraction": float(
            np.square(percussive).sum()
            / max(np.square(harmonic).sum() + np.square(percussive).sum(), 1e-12)
        ),
        "pulse_candidates": candidates,
        "onset_strength": onset,
        "hop_seconds": 512 / sr,
        "warning": "HPSS/onset/periodicity proxies do not establish tabla, theka or taal",
    }
