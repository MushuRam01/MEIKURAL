"""Bounded original-mix melody and recording tuning; explicitly unvalidated evidence."""

import importlib.metadata
import json
from pathlib import Path

import numpy as np
from ragsense.audio.stream import count_samples, windows
from ragsense.common import digest, file_hash, save_json


def extract_pitch(audio, cfg):
    import essentia.standard as es

    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid melody waveform")
    if (
        len(x) < cfg["frame_size"]
        or float(np.sqrt(np.mean(x.astype(float) ** 2))) < 1e-5
    ):
        return np.empty(0), np.empty(0), np.empty(0)
    peak = float(np.abs(x).max())
    x = x * min(1.0, 0.99 / max(peak, 1e-12))
    equal = es.EqualLoudness(sampleRate=cfg["sample_rate"])(x)
    algorithm = es.PredominantPitchMelodia(
        sampleRate=cfg["sample_rate"],
        frameSize=cfg["frame_size"],
        hopSize=cfg["hop_size"],
        minFrequency=cfg["min_frequency"],
        maxFrequency=cfg["max_frequency"],
        guessUnvoiced=False,
    )
    pitch, confidence = algorithm(equal)
    times = np.arange(len(pitch)) * cfg["hop_size"] / cfg["sample_rate"]
    keep = times < len(x) / cfg["sample_rate"]
    return (
        times[keep],
        pitch[keep].astype(np.float32),
        confidence[keep].astype(np.float32),
    )


def tuning_consensus(estimates, cluster_cents=50.0):
    f = np.asarray(estimates, dtype=float)
    if f.ndim != 1 or np.any(~np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("Invalid tonic observations")
    if not len(f):
        return {
            "selected_hz": None,
            "candidates": [],
            "agreement_fraction": None,
            "octave_alternatives": [],
            "status": "failed",
        }
    cents = 1200 * np.log2(f)
    groups = []
    for index in np.argsort(cents):
        for group in groups:
            if abs(cents[index] - np.median(cents[group])) <= cluster_cents:
                group.append(index)
                break
        else:
            groups.append([index])
    candidates = sorted(
        [
            {
                "frequency_hz": float(2 ** (np.median(cents[g]) / 1200)),
                "observations": len(g),
            }
            for g in groups
        ],
        key=lambda r: (-r["observations"], r["frequency_hz"]),
    )
    selected = candidates[0]["frequency_hz"]
    return {
        "selected_hz": selected,
        "candidates": candidates,
        "agreement_fraction": candidates[0]["observations"] / len(f),
        "octave_alternatives": [selected / 2, selected * 2],
        "status": "experimental_estimate",
        "calibrated_confidence": None,
        "interpretation": "Agreement is not calibrated confidence; stable octave errors remain possible",
    }


def recording_tuning(path, total, cfg, progress=None):
    import essentia.standard as es

    sr = cfg["sample_rate"]
    size = round(sr * cfg["block_seconds"])
    n = max(1, int(np.ceil(total / size)))
    chosen = set(
        np.linspace(
            0, n - 1, min(n, cfg["maximum_tonic_observations"]), dtype=int
        ).tolist()
    )
    estimator = es.TonicIndianArtMusic(
        sampleRate=sr,
        minTonicFrequency=cfg["min_tonic"],
        maxTonicFrequency=cfg["max_tonic"],
    )
    values = []
    observations = []
    failures = []
    for i, (start, audio) in enumerate(windows(path, sr, total, size, size)):
        if i not in chosen:
            continue
        if (
            len(audio) < cfg["frame_size"]
            or np.sqrt(np.mean(audio.astype(float) ** 2)) < 1e-5
        ):
            continue
        try:
            tonic = float(estimator(audio.astype(np.float32)))
        except RuntimeError as error:
            if "No peak locations" not in str(error):
                raise
            failures.append(
                {"start_s": start / sr, "reason": "No tonic salience peaks"}
            )
            continue
        if np.isfinite(tonic) and cfg["min_tonic"] <= tonic <= cfg["max_tonic"]:
            values.append(tonic)
            observations.append(
                {
                    "start_s": start / sr,
                    "end_s": (start + len(audio)) / sr,
                    "estimate_hz": tonic,
                }
            )
        if progress:
            progress(f"Tuning context {len(observations)}/{len(chosen)}")
    result = tuning_consensus(values, cfg["tonic_cluster_cents"])
    result["observations"] = observations
    result["failed_contexts"] = failures
    result["coverage_policy"] = (
        "Evenly spaced bounded contexts across recording; a single consensus for all relative-pitch features"
    )
    return result


def measurements(times, pitch, confidence, tonic, cfg):
    valid = (pitch > 0) & np.isfinite(pitch) & (confidence >= cfg["voicing_threshold"])
    dt = cfg["hop_size"] / cfg["sample_rate"]
    result = {
        "frames": len(pitch),
        "estimated_voiced_fraction": float(valid.mean()) if len(valid) else 0.0,
        "voiced_duration_s": float(valid.sum() * dt),
        "pitch_median_hz": float(np.median(pitch[valid])) if valid.any() else None,
        "status": "experimental_measurements",
        "named_musical_claims": [],
    }
    cents = np.full(len(pitch), np.nan, dtype=np.float32)
    if tonic is None or not valid.any():
        return result, cents
    cents[valid] = 1200 * np.log2(pitch[valid] / tonic)
    hist, edges = np.histogram(
        np.mod(cents[valid], 1200),
        bins=np.arange(0, 1225, 25),
        weights=confidence[valid],
    )
    result["pitch_class_occupancy"] = (
        (hist / hist.sum()).tolist() if hist.sum() else [0.0] * 48
    )
    result["pitch_class_bin_centres"] = (edges[:-1] + 12.5).tolist()
    result["register_cents_quantiles"] = np.quantile(
        cents[valid], [0.1, 0.5, 0.9]
    ).tolist()
    adjacent = valid[1:] & valid[:-1] & (np.diff(times) < 2.1 * dt)
    movement = np.diff(cents)[adjacent]
    result["ascending_movement_fraction"] = (
        float(np.mean(movement > 25)) if len(movement) else None
    )
    result["descending_movement_fraction"] = (
        float(np.mean(movement < -25)) if len(movement) else None
    )
    result["near_level_movement_fraction"] = (
        float(np.mean(np.abs(movement) <= 25)) if len(movement) else None
    )
    result["warning"] = (
        "Occupancy/movement do not uniquely identify a raag; no nyas/pakad/ornament labels inferred"
    )
    return result, cents


def analyse(path, cfg, cache_root, progress=None, with_tuning=True):
    path = Path(path)
    identity = digest(
        [
            file_hash(path),
            cfg,
            with_tuning,
            file_hash(__file__),
            importlib.metadata.version("essentia"),
        ]
    )
    folder = Path(cache_root) / identity
    if (folder / "COMPLETE").exists():
        result = json.loads((folder / "analysis.json").read_text())
        marker = json.loads((folder / "COMPLETE").read_text())
        if (
            file_hash(folder / "contour.npz") != marker["contour_sha256"]
            or file_hash(folder / "analysis.json") != marker["json_sha256"]
        ):
            raise ValueError("Melody cache corruption")
        return result, folder
    total = count_samples(path, cfg["sample_rate"])
    size = round(cfg["block_seconds"] * cfg["sample_rate"])
    tuning = (
        recording_tuning(path, total, cfg, progress)
        if with_tuning
        else {"selected_hz": None, "status": "not_estimated"}
    )
    all_t = []
    all_p = []
    all_c = []
    boundaries = []
    for start, audio in windows(path, cfg["sample_rate"], total, size, size):
        t, p, c = extract_pitch(audio, cfg)
        all_t.append(t + start / cfg["sample_rate"])
        all_p.append(p)
        all_c.append(c)
        boundaries.append(start / cfg["sample_rate"])
        if progress:
            progress(
                f"Melody {min(total, start + len(audio)) / cfg['sample_rate']:.0f}/{total / cfg['sample_rate']:.0f}s"
            )
    times = np.concatenate(all_t) if all_t else np.empty(0)
    pitch = np.concatenate(all_p) if all_p else np.empty(0)
    confidence = np.concatenate(all_c) if all_c else np.empty(0)
    features, cents = measurements(times, pitch, confidence, tuning["selected_hz"], cfg)
    result = {
        "file_checksum": file_hash(path),
        "identity": identity,
        "duration_s": total / cfg["sample_rate"],
        "algorithm": "Essentia PredominantPitchMelodia + TonicIndianArtMusic consensus",
        "essentia_version": importlib.metadata.version("essentia"),
        "configuration": cfg,
        "tuning": tuning,
        "measurements": features,
        "block_boundaries_s": boundaries,
        "scientific_status": "requires_independent_human_review",
        "gold_reference": cfg["trusted_gold_manifest"],
        "annotation_tonic_used": False,
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "contour.npz",
        time_s=times,
        pitch_hz=pitch,
        confidence=confidence,
        cents=cents,
    )
    save_json(folder / "analysis.json", result)
    save_json(
        folder / "COMPLETE",
        {
            "json_sha256": file_hash(folder / "analysis.json"),
            "contour_sha256": file_hash(folder / "contour.npz"),
        },
    )
    return result, folder
