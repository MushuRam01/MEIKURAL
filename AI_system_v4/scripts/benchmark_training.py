"""Bounded eight-chunk GPU forward/backward timing; never saves fitted weights."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap  # noqa: F401
import torch
from meikural import training
from meikural.common import config, music_state, save_json
from meikural.encoder import Encoder, pool


def step(model, optimizer, chunks, store, mixed):
    optimizer.zero_grad(set_to_none=True)
    z = training.encode_chunks(
        model, chunks, "cuda", store=store, mixed_precision=mixed
    )
    vector = pool(z, [1] * len(chunks))
    loss = torch.nn.functional.cross_entropy(
        model.classifier(vector)[None], torch.tensor([0], device="cuda")
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    return loss


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Benchmark requires a CUDA GPU with BF16 support")
    state = music_state()
    chunks = []
    for row in state["rows"]:
        if row["role"] != "fit":
            continue
        folder = state["folder"] / "recordings" / row["performance_id"]
        if not (folder / "COMPLETE.json").exists():
            continue
        expected = training.digest(
            [
                state["protocol"],
                row["audio_sha256"],
                state["chunks"][row["performance_id"]],
            ]
        )
        receipt = training.validate_receipt(folder, expected)
        for c in receipt["chunks"]:
            if c["status"] == "ready":
                chunks.append(
                    {"feature_path": folder / c["path"], "feature_sha256": c["sha256"]}
                )
                if len(chunks) == 8:
                    break
        if len(chunks) == 8:
            break
    if len(chunks) != 8:
        raise ValueError(
            "Need eight already-prepared fitting chunks; no extraction is launched"
        )
    store = training.FeatureStore(1)
    for c in chunks:
        store.get(c)
    cfg = config()
    training.config = lambda: cfg
    reports = []
    for microbatch, mixed in [(1, False), (4, True)]:
        cfg["encoder"]["microbatch_chunks"] = microbatch
        torch.manual_seed(42)
        model = Encoder(64, 61, 0.25).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        step(model, optimizer, chunks, store, mixed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        for _ in range(3):
            loss = step(model, optimizer, chunks, store, mixed)
        torch.cuda.synchronize()
        reports.append(
            {
                "microbatch_chunks": microbatch,
                "precision": "bf16" if mixed else "fp32",
                "seconds_per_eight_chunk_step": (time.perf_counter() - began) / 3,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "final_loss": float(loss.detach()),
                "finite_gradients": True,
            }
        )
        del model, optimizer, loss
        torch.cuda.empty_cache()
    result = {
        "protocol": state["protocol"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "scope": "four temporary optimizer steps per recipe; eight cached fitting chunks; not an epoch, generalisation result or end-to-end ETA",
        "timings": reports,
        "measured_step_speedup": reports[0]["seconds_per_eight_chunk_step"]
        / reports[1]["seconds_per_eight_chunk_step"],
    }
    save_json(
        Path(__file__).resolve().parents[1] / "docs/training_efficiency_002.json",
        result,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    from meikural.common import artifacts
    from scripts.prepare_dataset import writer

    with writer(artifacts() / ".gpu.lock"):
        main()
