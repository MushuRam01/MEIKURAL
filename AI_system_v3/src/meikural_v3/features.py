"""Versioned sequence features, sharing existing MERT tokens and experimental contours."""

import importlib.metadata
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from ragsense.audio.stream import blocks, decoder_version, windows

from meikural_v3.common import (
    ROOT,
    digest,
    file_hash,
    output,
    packages,
    save_json,
    save_npz,
    verified_npz,
    writer,
)


def tonic_candidates(observations, maximum=3):
    values = np.asarray([r["hz"] for r in observations], float)
    values = values[np.isfinite(values) & (values > 0)]
    if not len(values):
        return []
    phase = np.mod(1200 * np.log2(values / 55), 1200)
    remaining = np.ones(len(values), bool)
    result = []
    while remaining.any() and len(result) < maximum:
        distance = np.abs((phase[:, None] - phase[None, :] + 600) % 1200 - 600)
        neighbours = (distance <= 50) & remaining[None]
        index = np.argmax(neighbours.sum(1) * remaining)
        selected = neighbours[index] & remaining
        centre = np.angle(np.exp(2j * np.pi * phase[selected] / 1200).mean()) % (
            2 * np.pi
        )
        hz = 55 * 2 ** (centre / (2 * np.pi))
        result.append({"hz": float(hz), "support": float(selected.sum() / len(values))})
        remaining[selected] = False
    return result


def melody_grid(times, pitch, confidence, target, candidates, max_gap):
    """Interpolate only neighbouring voiced observations within the disclosed gap budget."""
    result = np.zeros((len(target), 32), np.float32)
    result[:, 7] = 1
    if len(times) < 2:
        return result
    left = np.clip(np.searchsorted(times, target, side="right") - 1, 0, len(times) - 2)
    right = left + 1
    keep = (
        (target >= times[left])
        & (target <= times[right])
        & (times[right] - times[left] <= max_gap)
        & (pitch[left] > 0)
        & (pitch[right] > 0)
    )
    f0 = np.interp(target, times, pitch)
    valid = keep & np.isfinite(f0) & (f0 > 0)
    cents = np.zeros(len(target))
    cents[valid] = 1200 * np.log2(f0[valid] / 55)
    result[valid, 0] = cents[valid] / 9600
    adjacent = valid[1:] & valid[:-1]
    delta = np.zeros(len(target))
    delta[1:] = np.where(adjacent, np.diff(cents), 0)
    result[:, 1] = np.clip(delta / 1200, -2, 2)
    result[1:, 2] = np.clip(np.where(adjacent, np.diff(delta), 0) / 1200, -2, 2)
    result[valid, 3] = np.clip(np.interp(target[valid], times, confidence), 0, 1)
    for i, candidate in enumerate(candidates):
        relative = cents - 1200 * math.log2(candidate["hz"] / 55)
        for harmonic in range(1, 4):
            result[valid, 8 + i * 8 + (harmonic - 1) * 2] = np.sin(
                2 * np.pi * harmonic * relative[valid] / 1200
            )
            result[valid, 9 + i * 8 + (harmonic - 1) * 2] = np.cos(
                2 * np.pi * harmonic * relative[valid] / 1200
            )
        result[:, 14 + i * 8] = candidate["support"]
        result[valid, 15 + i * 8] = 1
    return result


def rhythm_features(audio, sr=24000):
    import librosa

    hop, fft = sr // 100, 2048
    n = int(np.ceil(len(audio) / hop))
    padded = np.pad(audio, (fft // 2 - hop // 2, fft // 2 + hop))
    mel = torch.from_numpy(
        librosa.filters.mel(sr=sr, n_fft=fft, n_mels=128, fmin=30, fmax=sr / 2)
    )
    hann = torch.hann_window(fft)
    output = []
    for start in range(0, n, 1000):
        count = min(1000, n - start)
        part = torch.from_numpy(
            padded[start * hop : (start + count - 1) * hop + fft].copy()
        )
        spectrum = (
            torch.stft(part, fft, hop, window=hann, center=False, return_complex=True)
            .abs()
            .square()
        )
        output.append(torch.log1p(mel @ spectrum).T.numpy())
    return np.concatenate(output)


class Features:
    def __init__(self, cfg, registry):
        self.cfg, self.registry = cfg, registry
        self.base = output(cfg)
        if decoder_version() != registry.catalog.protocol["decoder"]:
            raise ValueError(
                "Decoder differs from the admitted shared encoder protocol"
            )
        self.encoder = None
        self._verified = {}
        self.melody_cfg = json.loads((ROOT / cfg["source_melody_config"]).read_text())
        from meikural_v2.common import feature_protocol

        self.melody_protocol = feature_protocol(self.melody_cfg)
        if self.melody_protocol != cfg["source_melody_protocol"]:
            raise ValueError("Shared experimental melody protocol changed")
        self.protocol_data = {
            "version": 1,
            "features_code": file_hash(__file__),
            "decoder": decoder_version(),
            "source_melody_protocol": self.melody_protocol,
            "shared_encoder_protocol": registry.catalog.settings["feature_protocol"],
            "device": cfg["device"],
            "interpolation_gap_seconds": cfg["cached_contour_gap_seconds"],
            "packages": {k: v for k, v in packages().items() if k != "Flask"},
            "librosa": importlib.metadata.version("librosa"),
            "shared_code": {
                str(p): file_hash(ROOT / p)
                for p in [
                    "AI_system/src/ragsense/audio/stream.py",
                    "AI_system/src/ragsense/music/melody.py",
                    "AI_system/src/ragsense/encoders/mert.py",
                    "AI_system_v2/src/meikural_v2/features.py",
                    "AI_system_v2/src/meikural_v2/common.py",
                ]
            },
            "audio": cfg["audio"],
            "encoder_adaptation": cfg["perception"].get("mert_lora"),
            "clock": "nominal_25hz_centres_0.02s_not_verified_receptive_field_centres",
        }
        self.protocol = digest(self.protocol_data)
        cache = (
            ROOT / cfg.get("feature_cache_root", str(self.base / "features"))
        ).resolve()
        if not cache.is_relative_to((ROOT / "AI_system_v3/artifacts").resolve()):
            raise ValueError("Feature cache must remain under V3 artifacts")
        self.folder = cache / self.protocol
        self.folder.mkdir(parents=True, exist_ok=True)
        save_json(self.folder / "protocol.json", self.protocol_data)

    def receipt_path(self, checksum):
        return self.folder / checksum / "receipt.json"

    def _load(self, path, sha):
        path = Path(path)
        signature = (str(path), sha, path.stat().st_size, path.stat().st_mtime_ns)
        if signature not in self._verified:
            if file_hash(path) != sha:
                raise ValueError("Feature provenance/corruption mismatch")
            self._verified[signature] = True
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    def prepare(self, path, row=None, progress=None):
        progress = progress or (lambda text: None)
        path = Path(path).resolve()
        checksum = file_hash(path)
        if row and checksum != row["file_checksum"]:
            raise ValueError("Raw source checksum changed")
        destination = self.receipt_path(checksum)
        with writer(destination.with_suffix(".lock")):
            if destination.exists():
                meta = json.loads(destination.read_text())
                if meta["checksum"] != checksum:
                    raise ValueError("Feature receipt/source identity mismatch")
                self.validate(meta)
                return str(destination)
            if (
                shutil.disk_usage(self.base).free
                < self.cfg["deployment"]["minimum_free_gib"] * 2**30
            ):
                raise RuntimeError("Disk reserve reached")
            if (
                sum(p.stat().st_size for p in self.folder.rglob("*.npz"))
                > self.cfg["cache_max_gib"] * 2**30
            ):
                raise RuntimeError("Feature cache quota reached")
            chunks = []
            decoded = 0
            for part in blocks(path, 24000):
                decoded += len(part)
                if len(chunks) % 8 == 0:
                    progress("Decoding bounded audio")
                if decoded > self.cfg["maximum_audio_seconds"] * 24000:
                    raise ValueError("Audio exceeds configured duration limit")
                chunks.append(part)
            audio = np.concatenate(chunks) if chunks else np.empty(0, np.float32)
            if not len(audio) or np.sqrt(np.mean(audio.astype(float) ** 2)) < 1e-5:
                raise ValueError("Insufficient audio evidence: empty/silent")
            duration = len(audio) / 24000
            from meikural_v2.features import extract

            shared = (
                ROOT
                / self.melody_cfg["artifact_root"]
                / "features"
                / self.melody_protocol
                / (checksum + ".npz")
            )
            if shared.exists():
                contour_meta = json.loads(shared.with_suffix(".json").read_text())
                contours = verified_npz(shared, contour_meta["payload_sha256"])
                if (
                    contour_meta["protocol"] != self.melody_protocol
                    or contour_meta["file_checksum"] != checksum
                ):
                    raise ValueError("Shared contour provenance mismatch")
            else:
                contour_root = self.folder.parent / "contours"
                with writer(contour_root / "locks" / (checksum + ".lock")):
                    contours, contour_meta = extract(
                        path,
                        dict(self.melody_cfg, artifact_root=str(contour_root)),
                        progress,
                    )
                shared = (
                    contour_root
                    / "features"
                    / self.melody_protocol
                    / (checksum + ".npz")
                )
            if abs(duration - contour_meta["duration_s"]) > 0.06:
                raise ValueError("Contour/audio clock disagreement")
            from meikural_v2.features import normalize

            normalised, gain = normalize(audio, self.melody_cfg["features"])
            rhythm = rhythm_features(normalised)
            target = (np.arange(len(rhythm)) + 0.5) / 100
            candidates = tonic_candidates(contour_meta["tonic_observations"])
            melody = melody_grid(
                contours["time_s"],
                contours["pitch_hz"],
                contours["confidence"],
                target,
                candidates,
                self.cfg["cached_contour_gap_seconds"],
            )
            melody[:, 5] = rhythm.mean(1) / 10
            melody[1:, 6] = np.maximum(np.diff(rhythm, axis=0), 0).mean(1)
            melody[target >= duration] = 0
            rhythm[target >= duration] = 0
            payload = destination.with_name("sequences.npz")
            estimated_bytes = (melody.size + rhythm.size) * 2
            if (
                shutil.disk_usage(self.base).free - estimated_bytes
                < self.cfg["deployment"]["minimum_free_gib"] * 2**30
            ):
                raise RuntimeError("Sequence payload would violate disk reserve")
            save_npz(
                payload,
                melody=melody.astype(np.float16),
                rhythm=rhythm.astype(np.float16),
            )
            matches = [r for r in self.registry.rows if r["file_checksum"] == checksum]
            cached = [
                r
                for r in self.registry.catalog.chunks
                if matches and r["inventory_id"] == matches[0]["inventory_id"]
            ]
            acoustic = []
            if cached:
                if self.registry.catalog.protocol["device"] != self.cfg["device"]:
                    raise ValueError(
                        "Runtime device differs from shared encoder protocol"
                    )
                for chunk in cached:
                    progress("Verifying shared encoder window")
                    info = self.registry.catalog.cache.get(chunk, validate_arrays=False)
                    if not info or info["status"] != "ok":
                        raise ValueError("Missing/failed shared MERT window")
                    key = info["cache_key"]
                    acoustic.append(
                        {
                            "path": str(
                                self.registry.catalog.cache_root
                                / key[:2]
                                / key
                                / "features.npz"
                            ),
                            "sha256": info["feature_sha256"],
                            "start_s": chunk["start_s"],
                            "end_s": chunk["end_s"],
                            "shared": True,
                            "cache_key": key,
                        }
                    )
            else:
                from ragsense.encoders.mert import FrozenMERT

                if self.encoder is None:
                    encoder_cfg = dict(
                        self.registry.catalog.protocol["encoder_config"],
                        device=self.cfg["device"],
                    )
                    encoder_path = self.base / "encoder_runtime.json"
                    save_json(encoder_path, encoder_cfg)
                    self.encoder = FrozenMERT(encoder_path)
                for start, waveform in windows(path, 24000, len(audio), 720000, 360000):
                    progress("Encoding raw window")
                    values = self.encoder.encode(waveform, 24000)
                    dest = destination.with_name(f"acoustic_{start}.npz")
                    tokens = values["tokens"][-1]
                    if (
                        shutil.disk_usage(self.base).free - tokens.size * 2
                        < self.cfg["deployment"]["minimum_free_gib"] * 2**30
                    ):
                        raise RuntimeError(
                            "Acoustic payload would violate disk reserve"
                        )
                    save_npz(
                        dest,
                        acoustic=tokens.astype(np.float16),
                        valid=np.ones(len(tokens), bool),
                    )
                    acoustic.append(
                        {
                            "path": str(dest),
                            "sha256": file_hash(dest),
                            "start_s": start / 24000,
                            "end_s": (start + len(waveform)) / 24000,
                            "shared": False,
                        }
                    )
            meta = {
                "checksum": checksum,
                "source_path": str(path),
                "protocol": self.protocol,
                "duration_s": duration,
                "payload": str(payload),
                "payload_sha256": file_hash(payload),
                "contour_source": str(shared),
                "contour_sha256": contour_meta["payload_sha256"],
                "tonic_candidates": candidates,
                "rhythm_gain": gain,
                "acoustic": acoustic,
                "status": "automatic_experimental_contours_not_reviewed_gold",
            }
            save_json(destination, meta)
            return str(destination)

    def validate(self, meta):
        if meta["protocol"] != self.protocol:
            raise ValueError("Feature protocol drift")
        self._load(meta["payload"], meta["payload_sha256"])
        self._load(meta["contour_source"], meta["contour_sha256"])
        for row in meta["acoustic"]:
            self._load(row["path"], row["sha256"])

    def load(self, receipt, device="cpu", window_limit=None, audio_path=None):
        meta = json.loads(Path(receipt).read_text())
        if Path(receipt).parent.name != meta["checksum"]:
            raise ValueError("Sequence receipt/content identity mismatch")
        if meta["protocol"] != self.protocol:
            raise ValueError("Feature protocol drift; rebuild under a new run")
        data = self._load(meta["payload"], meta["payload_sha256"])
        items = meta["acoustic"]
        if window_limit and len(items) > window_limit:
            items = [
                items[i]
                for i in np.linspace(0, len(items) - 1, window_limit).astype(int)
            ]
        result = []
        for row in items:
            acoustic = self._load(row["path"], row["sha256"])
            a = acoustic["tokens"][-1] if row["shared"] else acoustic["acoustic"]
            valid = acoustic["token_mask"] if row["shared"] else acoustic["valid"]
            start, end = row["start_s"], row["end_s"]
            n = len(a)
            position = start + (np.arange(n) + 0.5) / 25
            valid = valid & (position < end)
            lo = round(start * 100)
            m = data["melody"][lo : lo + n * 4]
            r = data["rhythm"][lo : lo + n * 4]
            m = np.pad(m, ((0, max(0, n * 4 - len(m))), (0, 0)))
            r = np.pad(r, ((0, max(0, n * 4 - len(r))), (0, 0)))
            values = {
                "acoustic": a.astype(np.float32),
                "melody": m.astype(np.float32),
                "rhythm": r.astype(np.float32),
                "valid": valid,
                "position": position.astype(np.float32),
            }
            if not all(np.isfinite(v).all() for v in values.values()):
                raise ValueError("Nonfinite sequence input")
            if not valid.any():
                continue
            if self.cfg["perception"].get("mert_lora", {}).get("enabled"):
                from ragsense.audio.segments import segment
                from ragsense.encoders.mert import prepare_waveform

                encoder_cfg = json.loads(
                    (
                        ROOT / self.cfg["perception"]["mert_lora"]["encoder_config"]
                    ).read_text()
                )
                source = Path(audio_path or meta["source_path"])
                stat = source.stat()
                signature = (
                    str(source),
                    meta["checksum"],
                    stat.st_size,
                    stat.st_mtime_ns,
                )
                if signature not in self._verified:
                    if file_hash(source) != meta["checksum"]:
                        raise ValueError(
                            "Adaptation waveform changed after feature preparation"
                        )
                    self._verified[signature] = True
                waveform, _ = prepare_waveform(
                    segment(source, start, end, 24000), 24000, encoder_cfg
                )
                values["waveform"] = waveform.astype(np.float32)
            result.append(
                {
                    **{
                        k: torch.from_numpy(v.copy())[None].to(device)
                        for k, v in values.items()
                    },
                    "start_s": start,
                    "end_s": end,
                }
            )
        return result, meta
