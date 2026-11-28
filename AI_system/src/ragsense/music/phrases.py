"""Bounded experimental reference contours and constrained, non-transposing DTW."""

import json
from pathlib import Path

import numpy as np
from numba import njit
from ragsense.audio.segments import segment
from ragsense.audio.stream import count_samples
from ragsense.common import ROOT, digest, file_hash, read_rows, save_json
from ragsense.music import melody
from ragsense.music.melody import extract_pitch, recording_tuning


@njit(cache=True)
def dtw_cost(a, b, band_fraction, pitch_class=False):
    n = len(a)
    m = len(b)
    if n == 0 or m == 0:
        return np.inf
    width = max(abs(n - m), int(np.ceil(max(n, m) * band_fraction)))
    dp = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), np.int32)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - width), min(m, i + width) + 1):
            distance = abs(a[i - 1] - b[j - 1])
            if pitch_class:
                distance = min(distance % 1200.0, 1200.0 - distance % 1200.0)
            options = (dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            k = np.argmin(np.array(options))
            pi = i - 1 if k != 1 else i
            pj = j - 1 if k != 0 else j
            dp[i, j] = distance + options[k]
            steps[i, j] = steps[pi, pj] + 1
    return dp[n, m] / max(1, steps[n, m])


def sampled_contour(times, pitch, confidence, tonic, threshold, start, end):
    if tonic is None or end <= start:
        return None
    grid = np.arange(start, end, 0.1)
    if not len(times) or len(grid) < 10:
        return None
    index = np.minimum(np.searchsorted(times, grid), len(times) - 1)
    valid = (
        (np.abs(times[index] - grid) < 0.1)
        & (pitch[index] > 0)
        & (confidence[index] >= threshold)
    )
    if np.mean(valid) < 0.8:
        return None
    missing = np.flatnonzero(~valid)
    if len(missing):
        runs = np.split(missing, np.where(np.diff(missing) > 1)[0] + 1)
        if max(map(len, runs)) > 5:
            return None
    values = np.zeros(len(grid), np.float32)
    values[valid] = 1200 * np.log2(pitch[index[valid]] / tonic)
    values[~valid] = np.interp(grid[~valid], grid[valid], values[valid])
    return values


def build_library(cfg, limit=8, progress=print):
    base = ROOT / cfg["output_root"]
    entries = read_rows(base / "annotations/entries.jsonl")
    settings = cfg["melody"]
    folder = base / "phrase_library"
    folder.mkdir(exist_ok=True)
    identity = digest(
        [
            file_hash(base / "annotations/entries.jsonl"),
            settings,
            limit,
            file_hash(__file__),
            file_hash(melody.__file__),
        ]
    )
    if (folder / "COMPLETE").exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["identity"] != identity:
            raise ValueError("Existing phrase pilot differs; use a new version")
        return manifest
    selected = []
    concepts = set()
    for row in sorted(entries, key=lambda r: r["id"]):
        if (
            row["kind"] != "phrase"
            or row["raw_flag"] != 2
            or row["annotation_status"] != "source_manual"
            or row["concept_id"] in concepts
        ):
            continue
        if (
            not settings["minimum_match_seconds"]
            <= row["end_s"] - row["start_s"]
            <= settings["maximum_match_seconds"]
        ):
            continue
        selected.append(row)
        concepts.add(row["concept_id"])
        if len(selected) >= limit:
            break
    tuning = {}
    kept = []
    curves = {}
    failures = []
    for i, row in enumerate(selected):
        progress(f"Phrase pilot {i + 1}/{len(selected)}: {row['concept_name']}")
        if file_hash(row["audio_path"]) != row["file_checksum"]:
            raise ValueError("Reference audio changed")
        if row["inventory_id"] not in tuning:
            total = count_samples(row["audio_path"], settings["sample_rate"])
            tuning[row["inventory_id"]] = recording_tuning(
                row["audio_path"], total, settings
            )
        tonic = tuning[row["inventory_id"]]["selected_hz"]
        audio = segment(
            row["audio_path"], row["start_s"], row["end_s"], settings["sample_rate"]
        )
        times, pitch, confidence = extract_pitch(audio, settings)
        curve = sampled_contour(
            times,
            pitch,
            confidence,
            tonic,
            settings["voicing_threshold"],
            0,
            len(audio) / settings["sample_rate"],
        )
        if curve is None:
            failures.append(
                {
                    "id": row["id"],
                    "reason": "Insufficient reliable pitch; no guessed contour",
                }
            )
            continue
        curves[row["id"]] = curve
        kept.append(dict(row, tonic=tuning[row["inventory_id"]], contour_key=row["id"]))
    np.savez_compressed(folder / "contours.npz", **curves)
    result = {
        "identity": identity,
        "references": kept,
        "failures": failures,
        "requested": len(selected),
        "usable": len(kept),
        "npz_sha256": file_hash(folder / "contours.npz"),
        "status": "experimental_bounded_pilot",
        "independent_musical_validation": False,
        "source": "training-only manual flag-2 intervals; pitch/Sa estimated from original audio; no supplied derived tonic used",
    }
    save_json(folder / "manifest.json", result)
    save_json(
        folder / "COMPLETE", {"manifest_sha256": file_hash(folder / "manifest.json")}
    )
    return result


def match_analysis(analysis, contour_path, library, cfg, maximum=5):
    library = Path(library)
    if not (library / "COMPLETE").exists():
        return []
    manifest = json.loads((library / "manifest.json").read_text())
    marker = json.loads((library / "COMPLETE").read_text())
    if marker["manifest_sha256"] != file_hash(library / "manifest.json") or manifest[
        "npz_sha256"
    ] != file_hash(library / "contours.npz"):
        raise ValueError("Phrase library checksum mismatch")
    tonic = analysis["tuning"]["selected_hz"]
    if tonic is None:
        return []
    with np.load(contour_path, allow_pickle=False) as data:
        t = data["time_s"]
        p = data["pitch_hz"]
        c = data["confidence"]
    best = []
    with np.load(library / "contours.npz", allow_pickle=False) as reference:
        for row in manifest["references"]:
            if row["file_checksum"] == analysis["file_checksum"]:
                continue
            source = reference[row["contour_key"]]
            length = row["end_s"] - row["start_s"]
            candidates = []
            for scale in [0.8, 1.0, 1.2]:
                duration = length * scale
                for start in np.arange(
                    0, max(0.0, analysis["duration_s"] - duration) + 0.01, 1.0
                ):
                    curve = sampled_contour(
                        t,
                        p,
                        c,
                        tonic,
                        cfg["voicing_threshold"],
                        start,
                        start + duration,
                    )
                    if curve is None:
                        continue
                    distance = float(dtw_cost(curve, source, cfg["dtw_band_fraction"]))
                    if np.isfinite(distance):
                        candidates.append(
                            (distance, float(start), float(duration), curve)
                        )
            if candidates:
                distance, start, duration, curve = min(candidates, key=lambda v: v[0])
                best.append(
                    {
                        "status": "experimental_contour_resemblance",
                        "reference": row,
                        "input_start_s": start,
                        "input_end_s": start + duration,
                        "register_aware_mean_cents_error": distance,
                        "pitch_class_mean_cents_error": float(
                            dtw_cost(curve, source, cfg["dtw_band_fraction"], True)
                        ),
                        "calibrated_confidence": None,
                        "warning": "Similarity to a source-annotated phrase; not proof of raag/pakad or uniqueness",
                    }
                )
    return sorted(best, key=lambda r: r["register_aware_mean_cents_error"])[:maximum]
