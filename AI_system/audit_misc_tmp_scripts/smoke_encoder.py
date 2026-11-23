"""Bounded real-audio encoder check. Does not fit a raag model or build corpus features."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.encoders.mert import FrozenMERT


def main():
    cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    manifest = ROOT / cfg["output_dir"] / "recordings.jsonl"
    rows = [json.loads(s) for s in manifest.read_text().splitlines()]
    row = next(
        r
        for r in rows
        if r["decode_ok"] and r["duration_seconds"] >= 90 and r["raag_labels"]
    )
    out = ROOT / "AI_system/artifacts/encoder"
    encoder = FrozenMERT()
    sr = encoder.cfg["sample_rate"]
    decode = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "error",
            "-ss",
            "60",
            "-i",
            row["source_path"],
            "-t",
            str(encoder.cfg["maximum_seconds"]),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    audio = np.frombuffer(decode.stdout, dtype="<f4").copy()
    if encoder.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    features = encoder.encode(audio, sr)
    repeated = encoder.encode(audio, sr)
    short = encoder.encode(audio[:sr], sr)
    if encoder.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    assert features["tokens"].shape == (2, 750, 1024)
    assert features["summary"].shape == (4096,)
    assert features["trajectory"].shape == (30, 2048)
    assert abs(np.linalg.norm(features["summary"]) - 1) < 1e-5
    difference = float(np.max(np.abs(features["summary"] - repeated["summary"])))
    assert difference < 1e-4, f"Repeated feature extraction differs by {difference}"
    assert short["tokens"].shape == (2, 25, 1024)
    assert not any(p.requires_grad for p in encoder.model.parameters())
    peak_cuda = torch.cuda.max_memory_allocated() if encoder.device == "cuda" else None
    original_device = encoder.device
    cpu_similarity = None
    if original_device == "cuda":
        encoder.model.to("cpu")
        encoder.device = "cpu"
        torch.set_num_threads(4)
        cpu_short = encoder.encode(audio[:sr], sr)
        cpu_similarity = float(np.dot(cpu_short["summary"], short["summary"]))
        assert cpu_similarity > 0.99, (
            f"CPU/CUDA feature disagreement: cosine={cpu_similarity}"
        )
    report = {
        "model_id": encoder.cfg["model_id"],
        "revision": encoder.cfg["revision"],
        "config_hash": features["config_hash"],
        "inventory_id": row["inventory_id"],
        "input_checksum": row["file_checksum"],
        "input_relative_path": row["relative_path"],
        "start_s": 60,
        "valid_duration_s": features["valid_duration_s"],
        "device": original_device,
        "gpu": torch.cuda.get_device_name(0) if original_device == "cuda" else None,
        "shapes": {
            k: list(v.shape) for k, v in features.items() if isinstance(v, np.ndarray)
        },
        "short_shapes": {
            k: list(v.shape) for k, v in short.items() if isinstance(v, np.ndarray)
        },
        "repeated_summary_max_abs_error": difference,
        "three_forward_passes_seconds": elapsed,
        "peak_cuda_allocated_bytes": peak_cuda,
        "cpu_short_summary_cosine": cpu_similarity,
        "trainable_parameters": sum(
            p.numel() for p in encoder.model.parameters() if p.requires_grad
        ),
        "total_parameters": sum(p.numel() for p in encoder.model.parameters()),
        "input_pcm_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in [
                "torch",
                "torchaudio",
                "transformers",
                "huggingface-hub",
                "numpy",
                "safetensors",
            ]
        },
        "limitations": [
            "Not a raag accuracy evaluation",
            "CPU checked on one-second excerpt only",
            "No corpus extraction, melody branch, retrieval index or model training",
        ],
    }
    np.savez_compressed(
        out / "smoke_features.npz",
        **{k: v for k, v in features.items() if isinstance(v, np.ndarray)},
    )
    (out / "smoke_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
