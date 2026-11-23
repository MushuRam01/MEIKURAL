# Foundation verification — 2026-11-23

## Audit

- All 108 recordings fully decoded; source size/mtime snapshot unchanged.
- Inventory JSONL, CSV and Parquet each contain 108 unique asset identities; all roles/splits remain unassigned.
- Completion marker agrees with manifest SHA-256 `8ce28f4df03b94f1dbafba978e5bc00c3f1f299d08a51667bf63473896613c50`.
- All 108 fingerprint files exist. No exact groups or candidates passed the configured heuristic. Excerpt-aware duplicate certification remains out of scope.
- Focused synthetic tests cover full decoding, corrupt media, missing labels, fingerprint screening, waveform preparation, padding-aware pooling and CPU fallback policy.

## Encoder

- Pinned model revision: `0c0c8c6f6e04dcc39d96f94e0be9978a74848906`.
- Actual parameters: 632,295,808; trainable: 0.
- Real recording excerpt: `Anaahata by Milind Malshe/Raag Basanti Kedar/Raag Basanti Kedar.mp3.mp3`, seconds 60–90.
- CUDA device: NVIDIA GeForce RTX 4070; batch one; bf16 autocast, float32 model/frontend.
- Tokens: `[2, 750, 1024]`; summary: `[4096]`; trajectory: `[30, 2048]`.
- One-second excerpt tokens: `[2, 25, 1024]`.
- Maximum absolute summary error for repeated GPU calls: 0.0.
- CPU/CUDA one-second summary cosine: 0.999980807. CPU forward executed on the same frozen model after moving it off GPU; full 30-second CPU throughput was not benchmarked.
- Peak allocated CUDA bytes: 2,704,533,504 (2.519 GiB). This excludes driver/other-process memory and is not a global VRAM budget.
- Two 30-second calls plus one one-second call took 0.573 seconds after model loading; this is a tiny warm-path check, not a corpus throughput benchmark.
- Config SHA-256: `11d15ffa1e8f39775b2030f638bce092e83ca379d362a62b15c8b231566e2f35`.

## Environment and checks

- Python 3.12 in root `.venv`; `.ruff_cache` was not used as an environment.
- torch: `2.9.0+cu126`
- torchaudio: `2.9.0+cu126`
- transformers: `4.53.2`
- huggingface-hub: `0.36.0`
- numpy: `2.5.4`
- safetensors: `0.7.0`

- FFmpeg 6.1.1-3ubuntu5 supplies probing, decoding and Chromaprint; no fpcalc executable or sudo installation was necessary.
- Repository base commit: `c907165a73cb3d48d3004c075d42cf97a3598e52`. New source is uncommitted; source hashes are recorded in `foundation_source_hashes.json`. This is not a claim that the base commit alone reproduces the new files.
- Full installed environment snapshot: `environment_snapshot.txt`; direct runtime/dev pins: `AI_system/requirements.txt`.
- `pip check`: no broken requirements.
- `pytest -q AI_system/tests`: 5 passed.
- `ruff check AI_system --exclude artifacts`: passed.

## Limits

No model training, corpus-wide feature extraction, retrieval evaluation, Sa/pitch estimator implementation, split generation, active-learning acquisition, LLM setup or deployment was performed. No raag accuracy or calibration claims follow from this check. Pitch/section/phrase annotation timelines were not exhaustively validated. Data licence and metadata review remain open. MERT weights are CC BY-NC 4.0.

Rerun tests and smoke checks after changing encoder/config/library versions. Preserve audit and feature versions once referenced by experiments.
