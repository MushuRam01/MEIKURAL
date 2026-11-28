"""Raw-audio melody distributions and time-delayed pitch surfaces; no annotation input."""

import json
import os
import uuid
from pathlib import Path

import numpy as np
from meikural_v2.common import digest, feature_protocol, file_hash, output, save_json
from ragsense.audio.stream import blocks
from ragsense.music.melody import extract_pitch


def normalize(x, cfg):
    rms = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    if rms < cfg["silence_rms"]:
        return np.asarray(x, dtype=np.float32), 0.0
    gain = min(
        cfg["target_rms"] / rms,
        cfg["maximum_gain"],
        cfg["peak_ceiling"] / max(float(np.abs(x).max()), 1e-12),
    )
    return np.asarray(x * gain, dtype=np.float32), gain


def tonic_consensus(values):
    """Cluster modulo octave so an octave error cannot move the pitch-class surface."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return None, 0.0
    phase = np.mod(1200 * np.log2(v / 55), 1200)
    distance = np.abs((phase[:, None] - phase[None, :] + 600) % 1200 - 600)
    members = distance[np.argmax((distance <= 50).sum(axis=1))] <= 50
    centre = np.angle(np.mean(np.exp(2j * np.pi * phase[members] / 1200))) % (2 * np.pi)
    hz = 55 * 2 ** (centre / (2 * np.pi))
    while hz < 65:
        hz *= 2
    return float(hz), float(members.mean())


def vector(pitch, times, tonic, cfg):
    p = np.asarray(pitch, dtype=float)
    t = np.asarray(times, dtype=float)
    valid = np.isfinite(p) & (p > 0)
    step = cfg["pitch_step_frames"] * cfg["hop_size"] / cfg["sample_rate"]
    if tonic is None or valid.sum() * step < cfg["minimum_voiced_seconds"]:
        raise ValueError("insufficient_melody: no tonic or too little voiced pitch")
    cents = np.full(len(p), np.nan)
    cents[valid] = np.round(1200 * np.log2(p[valid] / tonic), 6)
    pc = np.mod(cents[valid], 1200)
    hist, _ = np.histogram(pc, bins=cfg["histogram_bins"], range=(0, 1200))
    hist = hist / max(hist.sum(), 1)
    k = cfg["transition_bins"]
    notes = np.full(len(p), -1, dtype=int)
    notes[valid] = (
        np.floor(np.mod(cents[valid] + 50, 1200) / (1200 / k)).astype(int) % k
    )
    surfaces = []
    for lag_s in cfg["transition_lags_seconds"]:
        lag = max(1, round(lag_s / step))
        surface = np.zeros((k, k), dtype=float)
        if len(p) > lag:
            keep = (
                valid[:-lag]
                & valid[lag:]
                & (np.abs((t[lag:] - t[:-lag]) - lag * step) < step * 0.5)
            )
            np.add.at(surface, (notes[:-lag][keep], notes[lag:][keep]), 1)
        surface /= max(surface.sum(), 1)
        surfaces.append(surface)
    adjacent = valid[1:] & valid[:-1] & (np.diff(t) < step * 1.5)
    movement = np.diff(cents)[adjacent]
    interval, _ = np.histogram(
        np.clip(movement, -1225, 1225), bins=49, range=(-1225, 1225)
    )
    interval = interval / max(interval.sum(), 1)
    direction = []
    for selected in [movement > 25, movement < -25, np.abs(movement) <= 25]:
        h, _ = np.histogram(
            np.mod(cents[1:][adjacent][selected], 1200), bins=k, range=(0, 1200)
        )
        direction.extend((h / max(h.sum(), 1)).tolist())
    quality = [
        valid.mean(),
        min(valid.sum() * step / 30, 1),
        np.mean(np.abs(movement) < 25) if len(movement) else 0,
    ]
    x = np.concatenate(
        [
            np.sqrt(hist),
            np.sqrt(np.asarray(surfaces).ravel()),
            np.sqrt(interval),
            np.sqrt(direction),
            quality,
        ]
    ).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite musical features")
    return x


def extract(path, cfg, progress=None):
    """Bounded decode; only compact chronological contours retained, atomic verified cache."""
    path = Path(path)
    checksum = file_hash(path)
    protocol = feature_protocol(cfg)
    folder = output(cfg) / "features" / protocol
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / (checksum + ".npz")
    receipt = destination.with_suffix(".json")
    if destination.exists():
        meta = json.loads(receipt.read_text())
        if (
            file_hash(destination) != meta["payload_sha256"]
            or meta["protocol"] != protocol
        ):
            raise ValueError("Feature cache corruption/protocol mismatch")
        with np.load(destination, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}, meta
    c = cfg["features"]
    import essentia.standard as es

    tonic_model = es.TonicIndianArtMusic(
        sampleRate=c["sample_rate"],
        minTonicFrequency=c["min_tonic"],
        maxTonicFrequency=c["max_tonic"],
    )
    size = round(c["sample_rate"] * c["block_seconds"])
    buf = np.empty(0, np.float32)
    time_arrays = []
    pitches = []
    confidences = []
    observations = []
    failures = []
    offset = 0
    # Reservoir of bounded contexts selected deterministically by block number; all are acoustic observations.
    contexts = []

    def process(audio, start):
        audio, gain = normalize(audio, c)
        t, p, confidence = extract_pitch(audio, c)
        stride = c["pitch_step_frames"]
        time_arrays.append(t[::stride] + start / c["sample_rate"])
        pitches.append(p[::stride])
        confidences.append(confidence[::stride])
        if gain and len(audio) >= c["frame_size"]:
            key = int(digest([checksum, start])[:16], 16)
            contexts.append((key, start, audio.copy()))
            contexts.sort(key=lambda row: row[0])
            del contexts[c["maximum_tonic_observations"] :]
        if progress:
            progress(f"Melody {start / c['sample_rate']:.0f}s")

    for part in blocks(path, c["sample_rate"]):
        buf = np.concatenate([buf, part])
        while len(buf) >= size:
            process(buf[:size], offset)
            buf = buf[size:]
            offset += size
    if len(buf):
        process(buf, offset)
    duration = (offset + len(buf)) / c["sample_rate"]
    if duration <= 0:
        raise ValueError("Empty audio")
    for _, start, audio in contexts:
        try:
            hz = float(tonic_model(audio))
            if not np.isfinite(hz) or not c["min_tonic"] <= hz <= c["max_tonic"]:
                raise ValueError("Invalid tonic")
            observations.append({"start_s": start / c["sample_rate"], "hz": hz})
        except RuntimeError as error:
            if "No peak locations" not in str(error):
                raise
            failures.append(
                {
                    "start_s": start / c["sample_rate"],
                    "reason": "No tonic salience peaks",
                }
            )
    tonic, agreement = tonic_consensus([r["hz"] for r in observations])
    times = np.concatenate(time_arrays)
    pitch = np.concatenate(pitches)
    confidence = np.concatenate(confidences)
    vectors = []
    starts = []
    ends = []
    window_failures = []
    start = 0.0
    while True:
        end = min(duration, start + c["window_seconds"])
        keep = (times >= start) & (times < end)
        try:
            vectors.append(vector(pitch[keep], times[keep], tonic, c))
            starts.append(start)
            ends.append(end)
        except ValueError as error:
            window_failures.append(
                {"start_s": start, "end_s": end, "reason": str(error)}
            )
        if end >= duration:
            break
        start += c["stride_seconds"]
    data = {
        "X": np.stack(vectors) if vectors else np.empty((0, 724), np.float32),
        "start_s": np.asarray(starts),
        "end_s": np.asarray(ends),
        "time_s": times,
        "pitch_hz": pitch,
        "confidence": confidence,
    }
    tmp = destination.with_name(destination.stem + "." + uuid.uuid4().hex + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, destination)
    meta = {
        "file_checksum": checksum,
        "protocol": protocol,
        "duration_s": duration,
        "tonic_hz": tonic,
        "tonic_agreement": agreement,
        "tonic_observations": observations,
        "tonic_failures": failures,
        "window_failures": window_failures,
        "payload_sha256": file_hash(destination),
        "scientific_status": "automatic experimental melody; not expert-verified",
    }
    save_json(receipt, meta)
    return data, meta
