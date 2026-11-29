"""Audio-only V4 preparation. Source annotations and labels never enter measurements."""

import importlib.metadata
import itertools
import json
import os
import shutil
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soxr
from ragsense.audio.stream import blocks, decoder_version
from ragsense.common import digest, file_hash, save_json
from ragsense.music.melody import extract_pitch, tuning_consensus

from STFT_trial.src.ver1.preprocessing.features import (
    UnusableWindow,
    estimate_tonic,
    make_tonic_estimator,
    normalize,
    spectrogram,
)

ROOT = Path(__file__).resolve().parents[2]


def protocol(settings, dataset):
    """Deliberately excludes encoder dimension: every ablation consumes one cache."""
    data = {
        "settings": settings,
        "preprocessing": dataset,
        "decoder": decoder_version(),
        "code": {
            str(p): file_hash(ROOT / p)
            for p in (
                "AI_system_v4/meikural/preprocessing.py",
                "AI_system/src/ragsense/audio/stream.py",
                "AI_system/src/ragsense/music/melody.py",
                "STFT_trial/src/ver1/preprocessing/features.py",
            )
        },
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("numpy", "scipy", "librosa", "essentia", "soxr")
        },
        "pitch_clock": "nominal hop timestamps; block boundaries retained, not verified receptive-field centres",
        "mask_policy": "real frame centres only; padded STFT columns zeroed",
    }
    return digest(data), data


def estimate_global_tonic(audio, cfg, fallback, estimator=None):
    parameters = {
        k: v
        for k, v in cfg["tonic"].items()
        if k not in ("provided_usage", "estimated_hz_initially", "estimation_status")
    }
    real_cfg = dict(cfg, tonic=parameters)
    estimator = make_tonic_estimator(parameters) if estimator is None else estimator
    rate = cfg["audio"]["sample_rate"]
    result = {
        "hz": None,
        "scope": "recording",
        "status": "unavailable",
        "method": "Essentia TonicIndianArtMusic",
        "provided_tonic_used": False,
        "reviewed": False,
        "calibrated_confidence": None,
        "observations": [],
        "failures": [],
    }

    def attempt(part, start, kind):
        try:
            hz = estimate_tonic(normalize(part, cfg["audio"]), real_cfg, estimator)
            result["observations"].append(
                {
                    "hz": hz,
                    "start_seconds": start / rate,
                    "end_seconds": (start + len(part)) / rate,
                    "kind": kind,
                }
            )
            return hz
        except UnusableWindow as error:
            result["failures"].append(
                {"kind": kind, "start_seconds": start / rate, "reason": str(error)}
            )
            return None

    hz = attempt(audio, 0, "full_unpadded_recording")
    if hz is not None:
        result.update(hz=hz, status="experimental_full_recording_estimate")
        return result
    size = min(len(audio), round(fallback["seconds"] * rate))
    starts = np.unique(
        np.linspace(0, len(audio) - size, fallback["contexts"], dtype=int)
    )
    values = []
    for start in starts:
        if size == len(audio):
            break
        candidate = attempt(
            audio[start : start + size], int(start), "distributed_retry"
        )
        if candidate is not None:
            values.append(candidate)
    consensus = tuning_consensus(values, fallback["cluster_cents"])
    result["retry_consensus"] = consensus
    if (
        consensus["candidates"]
        and consensus["candidates"][0]["observations"] >= fallback["minimum_agreement"]
    ):
        result.update(
            hz=consensus["selected_hz"],
            status="experimental_distributed_retry_consensus",
        )
    return result


def contour(audio, cfg, pitch_cfg):
    source_rate = cfg["audio"]["sample_rate"]
    size = round(pitch_cfg["block_seconds"] * source_rate)
    arrays = {k: [] for k in ("time_s", "pitch_hz", "confidence", "block_id")}
    failures = []
    for index, start in enumerate(range(0, len(audio), size)):
        part = audio[start : start + size]
        try:
            part = normalize(part, cfg["audio"])
        except UnusableWindow:
            continue
        part = soxr.resample(part, source_rate, pitch_cfg["sample_rate"], quality="HQ")
        try:
            times, pitch, confidence = extract_pitch(part, pitch_cfg)
        except (ValueError, RuntimeError) as error:
            failures.append(
                {"start_seconds": start / source_rate, "reason": str(error)}
            )
            continue
        arrays["time_s"].append(times + start / source_rate)
        arrays["pitch_hz"].append(pitch)
        arrays["confidence"].append(confidence)
        arrays["block_id"].append(np.full(len(times), index, np.int32))
    result = {k: np.concatenate(v) if v else np.empty(0) for k, v in arrays.items()}
    result["block_id"] = result["block_id"].astype(np.int32)
    result["voiced"] = (
        np.isfinite(result["pitch_hz"])
        & (result["pitch_hz"] > 0)
        & (result["confidence"] >= pitch_cfg["voicing_threshold"])
    )
    result["pitch_hz"] = result["pitch_hz"].astype(np.float32)
    result["confidence"] = result["confidence"].astype(np.float32)
    return result, failures


def melodic_descriptor(track, tonic, cfg, pitch_cfg):
    """Histogram/register/event transitions; absent blocks have explicit validity flags."""
    n = len(track["time_s"])
    cents = np.full(n, np.nan, np.float32)
    dimension = cfg["histogram_bins"] + 3 + 144
    valid = np.asarray(track["voiced"], bool)
    dt = pitch_cfg["hop_size"] / pitch_cfg["sample_rate"]
    empty = {
        "descriptor": np.zeros(dimension, np.float32),
        "descriptor_valid": np.zeros(3, bool),
        "cents": cents,
        "event_start_s": np.empty(0),
        "event_end_s": np.empty(0),
        "event_cents": np.empty(0),
        "event_note": np.empty(0, np.int32),
    }
    if tonic is None or valid.sum() * dt < cfg["minimum_voiced_seconds"]:
        return empty
    cents[valid] = 1200 * np.log2(track["pitch_hz"][valid] / tonic)
    histogram = np.histogram(
        np.mod(cents[valid], 1200), bins=cfg["histogram_bins"], range=(0, 1200)
    )[0].astype(float)
    registers = np.array(
        [
            (cents[valid] < 0).sum(),
            ((cents[valid] >= 0) & (cents[valid] < 1200)).sum(),
            (cents[valid] >= 1200).sum(),
        ],
        float,
    )
    # Never join a phrase across unvoiced gaps or independently extracted blocks.
    note = np.full(n, -99999, np.int32)
    note[valid] = np.rint(cents[valid] / 100).astype(np.int32)
    events = []
    begin = None
    for i in range(n + 1):
        continuing = (
            i < n
            and valid[i]
            and begin is not None
            and note[i] == note[i - 1]
            and track["block_id"][i] == track["block_id"][i - 1]
            and track["time_s"][i] - track["time_s"][i - 1] <= 1.5 * dt
        )
        if begin is not None and not continuing:
            end = float(track["time_s"][i - 1] + dt)
            centre = float(np.median(cents[begin:i]))
            stable = (
                np.max(np.abs(cents[begin:i] - note[begin] * 100))
                <= cfg["note_tolerance_cents"]
            )
            if end - track["time_s"][begin] >= cfg["minimum_event_seconds"] and stable:
                events.append(
                    (
                        float(track["time_s"][begin]),
                        end,
                        centre,
                        int(note[begin]),
                        int(track["block_id"][begin]),
                    )
                )
            begin = None
        if i < n and valid[i] and begin is None:
            begin = i
    transitions = np.zeros((12, 12), float)
    for a, b in itertools.pairwise(events):
        if a[4] == b[4] and 0 <= b[0] - a[1] <= dt * 1.5:
            transitions[a[3] % 12, b[3] % 12] += 1
    pieces = [histogram, registers, transitions.ravel()]
    present = np.asarray([p.sum() > 0 for p in pieces])
    parts = [
        p / max(float(np.linalg.norm(p)), 1e-12) * weight
        for p, weight in zip(pieces, cfg["block_weights"])
    ]
    vector = np.concatenate(parts)
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    return dict(
        empty,
        cents=cents,
        descriptor=vector.astype(np.float32),
        descriptor_valid=present,
        event_start_s=np.asarray([e[0] for e in events]),
        event_end_s=np.asarray([e[1] for e in events]),
        event_cents=np.asarray([e[2] for e in events], np.float32),
        event_note=np.asarray([e[3] for e in events], np.int32),
    )


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_payload(path, checksum):
    if file_hash(path) != checksum:
        raise ValueError("Feature payload checksum mismatch: " + str(path))
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def validate_receipt(folder, expected=None):
    folder = Path(folder)
    marker = json.loads((folder / "COMPLETE.json").read_text())
    if file_hash(folder / "receipt.json") != marker["receipt_sha256"]:
        raise ValueError("Recording completion receipt changed")
    meta = json.loads((folder / "receipt.json").read_text())
    if expected is not None and meta["identity"] != expected:
        raise ValueError("Recording feature identity mismatch")
    for name, checksum in meta["files"].items():
        path = folder / name
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(folder.resolve())
            or file_hash(path) != checksum
        ):
            raise ValueError("Feature payload checksum/path mismatch: " + name)
    return meta


def prepare_recording(row, chunks, cfg, settings, cache, protocol_id, progress=print):
    path = Path(row["source_path"])
    if file_hash(path) != row["audio_sha256"]:
        raise ValueError("Source audio checksum changed")
    identity = digest([protocol_id, row["audio_sha256"], chunks])
    folder = Path(cache) / "recordings" / row["performance_id"]
    if (folder / "COMPLETE.json").exists():
        return validate_receipt(folder, identity)
    folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(folder).free < settings["minimum_free_gib"] * 2**30:
        raise RuntimeError("Feature extraction reached the disk reserve")
    if row["duration_seconds"] > settings["maximum_audio_seconds"]:
        raise ValueError("Recording exceeds configured memory/duration guard")
    audio = np.concatenate(list(blocks(path, cfg["audio"]["sample_rate"])))
    if len(audio) != row["total_samples"]:
        raise ValueError("Decoded samples differ from frozen V4 index")
    progress("whole-recording Sa")
    tonic = estimate_global_tonic(audio, cfg, settings["tonic_fallback"])
    save_json(folder / "tonic.json", tonic)
    progress("absolute pitch contour")
    track, failures = contour(audio, cfg, settings["pitch"])
    melody = melodic_descriptor(
        track, tonic["hz"], settings["baseline"], settings["pitch"]
    )
    melody["event_end_s"] = np.minimum(
        melody["event_end_s"], len(audio) / cfg["audio"]["sample_rate"]
    )
    atomic_npz(folder / "contour.npz", **track, **melody)
    entries = []
    for number, chunk in enumerate(chunks, 1):
        if shutil.disk_usage(folder).free < settings["minimum_free_gib"] * 2**30:
            raise RuntimeError("Feature extraction reached the disk reserve")
        part = audio[chunk["start_sample"] : chunk["end_sample"]]
        keep = (track["time_s"] >= chunk["start_seconds"]) & (
            track["time_s"] < chunk["end_seconds"]
        )
        local = {k: v[keep] for k, v in track.items()}
        described = melodic_descriptor(
            local, tonic["hz"], settings["baseline"], settings["pitch"]
        )
        frames = chunk["stft_shape"][1]
        mask = np.arange(frames) < chunk["valid_stft_frame_interval"][1]
        item = {
            "chunk_id": chunk["chunk_id"],
            "tonic_hz": tonic["hz"],
            "status": "unavailable",
            "reason": None,
        }
        payload = {
            "valid_frames": mask,
            "descriptor": described["descriptor"],
            "descriptor_valid": described["descriptor_valid"],
            "start_sample": np.asarray(chunk["start_sample"]),
            "valid_samples": np.asarray(chunk["valid_samples"]),
        }
        try:
            normalized = normalize(part, cfg["audio"])
            onset = librosa.onset.onset_strength(
                y=normalized,
                sr=cfg["audio"]["sample_rate"],
                hop_length=cfg["spectrogram"]["hop_length"],
            )
            envelope = np.zeros(frames, np.float32)
            envelope[: min(frames, len(onset))] = onset[:frames]
            envelope[~mask] = 0
            payload["onset_strength"] = envelope
            if tonic["hz"] is not None:
                matrix = spectrogram(
                    np.pad(normalized, (0, chunk["right_padding_samples"])),
                    tonic["hz"],
                    cfg,
                )
                if (
                    list(matrix.shape) != chunk["stft_shape"]
                    or not np.isfinite(matrix).all()
                ):
                    raise ValueError("Unexpected V4 spectrogram shape/values")
                matrix[:, ~mask] = 0
                payload["stft"] = matrix.astype(np.float16)
                item["status"] = "ready"
            else:
                item["reason"] = (
                    "global_tonic_unavailable; absolute pitch/onset retained"
                )
        except UnusableWindow as error:
            item["reason"] = str(error)
        payload_path = folder / "chunks" / (chunk["chunk_id"] + ".npz")
        atomic_npz(payload_path, **payload)
        item.update(
            path=str(payload_path.relative_to(folder)), sha256=file_hash(payload_path)
        )
        entries.append(item)
        progress(f"chunks {number}/{len(chunks)}; CNN {item['status']}")
    if file_hash(path) != row["audio_sha256"]:
        raise ValueError("Source audio changed during preparation")
    files = {
        "contour.npz": file_hash(folder / "contour.npz"),
        "tonic.json": file_hash(folder / "tonic.json"),
    }
    files.update({e["path"]: e["sha256"] for e in entries})
    meta = {
        "identity": identity,
        "performance_id": row["performance_id"],
        "audio_sha256": row["audio_sha256"],
        "protocol": protocol_id,
        "tonic": tonic,
        "chunks": entries,
        "pitch_failures": failures,
        "files": files,
        "descriptor_available": bool(melody["descriptor_valid"][:2].all()),
        "scientific_status": "experimental_audio_estimates_require_independent_review",
        "annotation_tonic_used": False,
    }
    save_json(folder / "receipt.json", meta)
    save_json(
        folder / "COMPLETE.json", {"receipt_sha256": file_hash(folder / "receipt.json")}
    )
    return meta
