"""Bounded actual pinned-encoder LoRA mechanics check; never a musical benchmark."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

import soundfile as sf
import torch
from meikural_v3.common import config, output, save_json
from meikural_v3.data import Registry
from meikural_v3.features import Features
from meikural_v3.model import Hierarchy
from ragsense.audio.segments import segment


def main():
    cfg = config(ROOT / "AI_system_v3/configs/lora.json")
    tag = "lora_check_" + str(time.time_ns())
    cfg.update(version=tag, artifact_root="AI_system_v3/artifacts/" + tag)
    torch.set_num_threads(4)
    torch.manual_seed(27)
    registry = Registry(cfg)
    source = next(row for row in registry.rows if row["role"] == "fit")
    base = output(cfg)
    probe = base / "fitting_excerpt.wav"
    sf.write(
        probe, segment(source["source_path"], 0, 2, 24000), 24000, subtype="PCM_16"
    )
    extractor = Features(cfg, registry)
    receipt = extractor.prepare(probe)
    windows, _ = extractor.load(receipt, "cuda", audio_path=probe)
    began = time.monotonic()
    model = Hierarchy(cfg["perception"], 61).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(windows)
        loss = result["logits"].float().square().mean()
    loss.backward()
    gradients = [p.grad for p in model.frontend.parameters() if p.grad is not None]
    assert any(float(g.abs().sum()) > 0 for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)
    assert all(p.grad is None for p in model.frontend.backbone.parameters())
    assert not any("backbone" in key for key in model.state_dict())
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        expected = model(windows)["logits"].float().cpu()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, base / "numeric_probe.pt")
    parameters = sum(p.numel() for p in model.parameters())
    adapted = sum(p.numel() for p in model.frontend.parameters())
    model.cpu()
    del model, optimizer, result
    torch.cuda.empty_cache()
    restored = Hierarchy(cfg["perception"], 61).cuda().eval()
    restored.load_state_dict(
        torch.load(base / "numeric_probe.pt", weights_only=True, map_location="cuda")
    )
    with torch.inference_mode():
        actual = restored(windows)["logits"].float().cpu()
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)
    report = {
        "status": "passed",
        "version": tag,
        "scope": "Actual pinned MERT CUDA LoRA on two seconds derived from fitting audio; squared-logit numerical objective, no musical label or accuracy",
        "duration_s": 2,
        "trainable_custom_plus_adapter_parameters": parameters,
        "adapter_parameters": adapted,
        "base_gradients_absent": True,
        "adapter_gradients_finite_and_nonzero": True,
        "base_weights_excluded_from_saved_state": True,
        "reload_logits_equal": True,
        "rotary_cache_precision": "float32",
        "elapsed_seconds": time.monotonic() - began,
    }
    save_json(base / "verification.json", report)
    save_json(ROOT / "AI_system_v3/artifacts/lora_delivery_latest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
