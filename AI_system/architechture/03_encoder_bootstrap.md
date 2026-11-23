# Frozen encoder bootstrap

## Exact initial choice

- Model: [`m-a-p/MERT-v2-30s`](https://huggingface.co/m-a-p/MERT-v2-30s).
- Revision: `0c0c8c6f6e04dcc39d96f94e0be9978a74848906`.
- Weight SHA-256: `e1643052104f24d4da39178b2253dfc8f7136a4999bd5541d3ec953f823d3c4f`.
- Licence: CC BY-NC 4.0. Research setup; no commercial permission inferred.
- Local snapshot: ignored `AI_system/artifacts/encoder/mert-v2-30s/`; 2,529,812,848-byte safetensors weights. No audio or metadata uploaded. Network access was used only for package/model downloads and official documentation.
- Actual model source was reviewed before execution: Torch/torchaudio/Transformers inference code; no shell or network actions in the two model Python files. Source/config hashes and checkpoint digest are checked locally at load.

This matches the architectural target, rather than the older 95M/330M MERT family. The model internally computes its pretrained log-mel frontend; we supply raw mono waveform, not old STFT image features.

## Configured interface

`AI_system/configs/encoder.json` is the initial encoder configuration. `FrozenMERT.encode(audio, sample_rate)` accepts a finite one-dimensional waveform or samples-by-channels array for **one window of at most 30 seconds**; it rejects oversized input rather than silently truncating a performance.

- Mono channel mean, polyphase resampling to 24,000 Hz.
- Conservative attenuation only if the resampled peak exceeds 0.99; no RMS standardisation or amplification. The pinned processor has `do_normalize=false`. Old CNN gain settings must not be copied blindly into a different pretrained frontend.
- Minimum 1,025 valid samples, from the checkpoint. Near silence below RMS `1e-5` reports `insufficient_audio` as a validation error for the future orchestrator to translate into typed status.
- Frozen evaluation-mode model, seed 2026, batch one. CUDA auto-select with bf16 autocast and float32 frontend; CPU uses float32. Explicit unavailable CUDA fails. Runtime/OOM errors propagate without hidden fallback.
- SDPA attention; no flash-attn installation. Existing Torch 2.9.0+cu126 retained and paired with torchaudio 2.9.0+cu126. Transformers 4.53.2 matches the publisher's reference, and compatibility with existing Torch was verified by execution.
- Selected one-based blocks **L4 and L24**. Checkpoint `hidden_states[0]` is block L1, so indices are **3 and 23**. The PDF's “Layer 23 contextual” wording is ambiguous with zero-based indexing; we explicitly choose the final block L24 here. Whether L23 or another layer works better for raag is an ablation, not a proven musical interpretation.

For each selected layer, mean and population standard deviation over valid frames are concatenated. Concatenate both layers and L2-normalise to a 4,096-dimensional summary. Concatenate the two layer streams and average within consecutive one-second intervals to obtain 2,048-dimensional trajectory steps. Retain partial-step duration and selected token arrays. These representations are numerical features; latent coordinates do not have assigned swara meanings.

At 30 seconds, observed shapes are tokens `2 × 750 × 1024`, summary `4096`, trajectory `30 × 2048`. The adapter asserts configured checkpoint dimensions and actual hidden-state count. The upcoming chunk/cache block must preserve global offsets, masks, overlap handling and input/output provenance. This initial single-window adapter does not yet implement a resumable whole-recording extractor or tonic branch.

## Commands (repository root)

```bash
# Existing environment is .venv, not .ruff_cache
source .venv/bin/activate
python3 AI_system/audit_misc_tmp_scripts/setup_encoder.py
python3 AI_system/audit_misc_tmp_scripts/smoke_encoder.py
python3 -m pytest -q AI_system/tests
```

Setup explicitly downloads the pinned snapshot and verifies weights; normal encoder loading is local-only. Full extraction/training commands do not exist yet. No encoder fine-tuning, raag fitting, reference index or learning loop has been run. `docs/` remains reserved for finalised block implementation/deployment documentation.

## Verification

Exact measured results are in `04_verification.md`, generated from the smoke report. A single excerpt establishes execution/shape compatibility, not feature suitability, calibration, generalisation, throughput budgets or raag accuracy. Repeated-run tolerance on this device does not guarantee bitwise equality across drivers, devices or library versions.
