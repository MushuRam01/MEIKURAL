"""Content-addressed, atomic single-writer feature cache; no model fitting."""

import argparse
import importlib.metadata
import json
import os
import shutil
import tempfile
import time
import uuid
from collections import defaultdict
from pathlib import Path

import numpy as np
from ragsense.audio.stream import decoder_version, windows
from ragsense.common import ROOT, digest, file_hash, load_config, read_rows, save_json

EXTRACTION_SOURCES = (
    "common.py",
    "audio/stream.py",
    "encoders/mert.py",
    "features/cache.py",
)


def extraction_code_hashes(root=ROOT):
    return {
        str(Path("AI_system/src/ragsense") / name): file_hash(
            root / "AI_system/src/ragsense" / name
        )
        for name in EXTRACTION_SOURCES
    }


def make_protocol(cfg):
    from ragsense.encoders.mert import select_device

    encoder = json.loads((ROOT / cfg["encoder_config"]).read_text())
    if (
        encoder["sample_rate"] != cfg["sample_rate"]
        or encoder["maximum_seconds"] < cfg["window_seconds"]
    ):
        raise ValueError("Encoder incompatible with frozen chunk index")
    return {
        "protocol_version": 2,
        "encoder_config": encoder,
        "frame_rate": encoder["expected_frame_rate"],
        "trajectory_step_seconds": encoder["trajectory_step_seconds"],
        "checkpoint_sha256": json.loads(
            (ROOT / encoder["local_model_dir"] / "snapshot_provenance.json").read_text()
        )["weights_sha256"],
        "decoder": decoder_version(),
        "code": extraction_code_hashes(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["torch", "torchaudio", "transformers", "numpy", "scipy"]
        },
        "device": select_device(encoder["device"]),
    }


def cache_identity(chunk, protocol):
    return digest(
        {
            "protocol": protocol,
            "audio_sha256": chunk["file_checksum"],
            "start_sample": chunk["start_sample"],
            "valid_samples": chunk["valid_samples"],
            "window_samples": chunk["window_samples"],
            "sample_rate": chunk["sample_rate"],
        }
    )


class FeatureCache:
    def __init__(self, root, protocol, minimum_free_gib=10, maximum_gib=50):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.protocol = protocol
        self.minimum = minimum_free_gib * 2**30
        self.maximum = maximum_gib * 2**30
        self.used = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def get(self, chunk, validate_arrays=True):
        key = cache_identity(chunk, self.protocol)
        folder = self.root / key[:2] / key
        marker = folder / "status.json"
        if not marker.exists():
            return None
        info = json.loads(marker.read_text())
        if info["cache_key"] != key or info["protocol_hash"] != digest(self.protocol):
            raise ValueError("Feature cache identity mismatch")
        if info["status"] == "ok":
            path = folder / "features.npz"
            if not path.exists() or file_hash(path) != info["feature_sha256"]:
                raise ValueError("Corrupt feature cache")
            if validate_arrays:
                with np.load(path, allow_pickle=False) as data:
                    if not all(np.isfinite(data[k]).all() for k in data.files):
                        raise ValueError("Nonfinite cached features")
        elif info["status"] != "insufficient_audio":
            raise ValueError("Invalid cache status")
        return dict(
            info, inventory_id=chunk["inventory_id"], chunk_id=chunk["chunk_id"]
        )

    def record(self, chunk, info, hit):
        receipt = dict(
            info,
            chronological_index=chunk.get("chronological_index"),
            file_checksum=chunk["file_checksum"],
            start_sample=chunk["start_sample"],
            cache_hit=hit,
        )
        save_json(
            self.root
            / "receipts"
            / (digest([chunk["inventory_id"], chunk["start_sample"]]) + ".json"),
            receipt,
        )
        return receipt

    def put(self, chunk, features, reason=None):
        key = cache_identity(chunk, self.protocol)
        folder = self.root / key[:2] / key
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.root).free < self.minimum:
            raise RuntimeError("Feature cache free-disk reserve reached")
        info = {
            "cache_key": key,
            "protocol_hash": digest(self.protocol),
            "chunk_id": chunk["chunk_id"],
            "inventory_id": chunk["inventory_id"],
            "valid_duration_s": chunk["valid_duration_s"],
            "start_sample": chunk["start_sample"],
            "valid_samples": chunk["valid_samples"],
            "right_padding_samples": chunk["right_padding_samples"],
            "status": "insufficient_audio" if reason else "ok",
            "reason": reason,
        }
        if features is not None:
            arrays = {
                k: v.astype(
                    np.float32
                    if k in {"summary", "trajectory_valid_duration_s"}
                    else np.float16
                )
                for k, v in features.items()
                if isinstance(v, np.ndarray)
            }
            if not arrays or not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError("Nonfinite/empty features")
            tokens = arrays["tokens"].shape[1]
            maximum = round(
                chunk["window_samples"]
                / chunk["sample_rate"]
                * self.protocol["frame_rate"]
            )
            if tokens > maximum:
                raise ValueError("Encoder output exceeds window")
            arrays["token_mask"] = np.arange(maximum) < tokens
            arrays["tokens"] = np.pad(
                arrays["tokens"], ((0, 0), (0, maximum - tokens), (0, 0))
            )
            step = self.protocol.get("trajectory_step_seconds", 1)
            steps = int(np.ceil(chunk["window_samples"] / chunk["sample_rate"] / step))
            valid_steps = len(arrays["trajectory"])
            if valid_steps > steps:
                raise ValueError("Trajectory exceeds window")
            arrays["trajectory_mask"] = np.arange(steps) < valid_steps
            arrays["trajectory"] = np.pad(
                arrays["trajectory"], ((0, steps - valid_steps), (0, 0))
            )
            arrays["trajectory_valid_duration_s"] = np.pad(
                arrays["trajectory_valid_duration_s"], (0, steps - valid_steps)
            )
            arrays["valid_sample_interval"] = np.array(
                [0, chunk["valid_samples"]], dtype=np.int64
            )
            estimate = sum(a.nbytes for a in arrays.values())
            if shutil.disk_usage(self.root).free - estimate < self.minimum:
                raise RuntimeError("Feature write would violate free-disk reserve")
            if self.used + estimate > self.maximum:
                raise RuntimeError("Feature cache quota reached")
            descriptor, temporary = tempfile.mkstemp(
                dir=folder, prefix=".writing_", suffix=".npz"
            )
            try:
                with os.fdopen(descriptor, "wb") as stream:
                    np.savez_compressed(stream, **arrays)
                    stream.flush()
                    os.fsync(stream.fileno())
                old = (
                    (folder / "features.npz").stat().st_size
                    if (folder / "features.npz").exists()
                    else 0
                )
                os.replace(temporary, folder / "features.npz")
                self.used += (folder / "features.npz").stat().st_size - old
            finally:
                Path(temporary).unlink(missing_ok=True)
            info["feature_sha256"] = file_hash(folder / "features.npz")
            info["gain"] = float(features["gain"])
            info["shapes"] = {k: list(v.shape) for k, v in arrays.items()}
        save_json(folder / "status.json", info)
        return info


def extract(selected, cfg, encoder, cache):
    groups = defaultdict(list)
    for chunk in selected:
        groups[chunk["inventory_id"]].append(chunk)
    results = []
    for asset, requested in groups.items():
        requested.sort(key=lambda r: r["start_sample"])
        existing = {r["start_sample"]: cache.get(r) for r in requested}
        missing = {
            r["start_sample"]: r
            for r in requested
            if existing[r["start_sample"]] is None
        }
        for row in requested:
            cached = existing[row["start_sample"]]
            if cached:
                results.append(cache.record(row, cached, True))
        if not missing:
            continue
        first = requested[0]
        path = ROOT / cfg["dataset_root"] / first["audio_path"]
        if file_hash(path) != first["file_checksum"]:
            raise ValueError("Audio changed since indexing")
        if (
            digest([first["file_checksum"], cfg["sample_rate"], decoder_version()])
            != first["decode_identity"]
        ):
            raise ValueError("Decoder/sample-index mismatch")
        stream = windows(
            path,
            cfg["sample_rate"],
            first["total_samples"],
            first["window_samples"],
            round(cfg["stride_seconds"] * cfg["sample_rate"]),
        )
        try:
            for start, audio in stream:
                if start not in missing:
                    continue
                row = missing.pop(start)
                try:
                    features = encoder.encode(audio, cfg["sample_rate"])
                except ValueError as error:
                    if not str(error).startswith("insufficient_audio:"):
                        raise
                    result = cache.put(row, None, str(error))
                else:
                    result = cache.put(row, features)
                results.append(cache.record(row, result, False))
                print(
                    f"{asset} start={start / cfg['sample_rate']:.3f}s {result['status']}",
                    flush=True,
                )
                if not missing:
                    break
        finally:
            stream.close()
        if missing:
            raise ValueError("Indexed chunks missing from audio")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument(
        "--experiment", choices=["primary", "combined"], default="primary"
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--asset-id")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--limit", type=int)
    scope.add_argument("--all", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output = ROOT / cfg["output_root"]
    if args.limit is not None and args.limit <= 0:
        raise ValueError("Limit must be positive")
    marker = json.loads((output / "COMPLETE").read_text())
    report = json.loads((output / "report.json").read_text())
    identity = json.loads((output / "identity.json").read_text())
    if digest(cfg) != report["config_hash"] or digest(identity) != marker["identity"]:
        raise ValueError("Frozen stage configuration/identity mismatch")
    if identity["audio_code_sha256"] != file_hash(
        ROOT / "AI_system/src/ragsense/audio/stream.py"
    ):
        raise ValueError("Audio implementation differs from frozen sample index")
    if (
        file_hash(output / "report.json") != marker["report_sha256"]
        or file_hash(output / "chunks.jsonl") != report["chunk_index_sha256"]
        or file_hash(output / "recordings.jsonl") != report["recordings_sha256"]
    ):
        raise ValueError("Stage index incomplete or changed")
    chunks = read_rows(output / "chunks.jsonl")
    chosen = [
        r
        for r in chunks
        if r[args.experiment + "_split"] == args.split
        and (not args.asset_id or r["inventory_id"] == args.asset_id)
    ]
    chosen = chosen if args.all else chosen[: args.limit]
    if not chosen:
        raise ValueError("No matching indexed chunks")
    from ragsense.encoders.mert import FrozenMERT

    protocol = make_protocol(cfg)
    cache_root = output / "features" / digest(protocol)
    cache = FeatureCache(
        cache_root, protocol, cfg["cache_min_free_gib"], cfg["cache_max_gib"]
    )
    # One writer per protocol namespace; crashes leave data without a completion marker
    # which is safely regenerated, but simultaneous writers are explicitly refused.
    lock = cache_root / ".writer.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(
            "Cache writer lock exists; verify no writer before removing a stale lock"
        ) from error
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        save_json(cache_root / "protocol.json", protocol)
        run_path = cache_root / "runs" / (uuid.uuid4().hex + ".json")
        run = {
            "status": "running",
            "experiment": args.experiment,
            "split": args.split,
            "selected": len(chosen),
            "selection": [
                {
                    "inventory_id": r["inventory_id"],
                    "chronological_index": r["chronological_index"],
                    "chunk_id": r["chunk_id"],
                }
                for r in chosen
            ],
            "chunk_index_sha256": report["chunk_index_sha256"],
            "protocol_hash": digest(protocol),
            "cache_root": str(cache_root),
        }
        save_json(run_path, run)
        started = time.perf_counter()
        try:
            missing = sum(
                cache.get(row, validate_arrays=False) is None for row in chosen
            )
            # Conservative uncompressed estimate, including masks and trajectory arrays.
            ec = protocol["encoder_config"]
            frames = round(cfg["window_seconds"] * protocol["frame_rate"])
            estimate = missing * (
                len(ec["selected_layers_one_based"])
                * frames
                * ec["expected_hidden_size"]
                * 2
                + cfg["window_seconds"]
                * len(ec["selected_layers_one_based"])
                * ec["expected_hidden_size"]
                * 2
                + 32768
            )
            if (
                cache.used + estimate > cache.maximum
                or shutil.disk_usage(cache_root).free - estimate < cache.minimum
            ):
                raise RuntimeError(
                    "Extraction preflight exceeds quota/free-disk reserve"
                )
            encoder = FrozenMERT(ROOT / cfg["encoder_config"]) if missing else None
            results = extract(chosen, cfg, encoder, cache)
            if len(results) != len(chosen):
                raise ValueError("Incomplete selected-window coverage")
            run.update(
                status="complete",
                results=results,
                seconds=time.perf_counter() - started,
                feature_failures=sum(r["status"] != "ok" for r in results),
                cache_hits=sum(r["cache_hit"] for r in results),
            )
            save_json(run_path, run)
            save_json(output / "last_cache_run.json", run)
            print(
                json.dumps(
                    {
                        "selected": len(chosen),
                        "cache_hits": run["cache_hits"],
                        "cache_root": str(cache_root),
                        "run_path": str(run_path),
                    },
                    indent=2,
                )
            )
        except Exception as error:
            run.update(
                status="failed", error=str(error), seconds=time.perf_counter() - started
            )
            save_json(run_path, run)
            raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
