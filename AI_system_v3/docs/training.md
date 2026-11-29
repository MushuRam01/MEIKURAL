# Prepare and train V3

> Historical context. Use [the profile 003 master guide](master_003.md) for current commands. Old pilot weights/diagnostics were cleaned after preserving their outcome; the optional helper needs an existing compatible release.

This is the historical 001 guide. Use the [002 pipeline guide](pipeline_002.md) for the corrected sampler, already prepared pilot, new roles, external evaluator, real LoRA and downstream commands. The 001 settings remain available as `configs/system_001.json`; do not launch the old two-group contrastive recipe.

The runnable profile is `configs/system.json`, version `raag_v3_001`. It uses the existing pinned frozen MERT encoder and the corrected combined-development registry. The design JSON remains a separate architectural reference. Full preparation/training has **not** been launched as part of the build; only bounded mechanics runs were performed.

Run from the populated project workspace: the raw corpus and frozen V1/V2 registries, encoder caches and melody contours are ignored local dependencies, not files shipped by Git. A fresh checkout needs those existing sources in place. The audit refuses missing or changed provenance rather than silently reconstructing a different experiment.

## Quick checks

From repository root, use the existing CUDA environment:

```bash
.venv/bin/python3 AI_system_v3/run.py audit
.venv/bin/python3 -m pytest -q AI_system_v3/tests AI_system_v2/tests AI_system/tests
.venv/bin/python3 AI_system_v3/run.py smoke --epochs 1
```

The smoke command prepares six short existing HF excerpts: one clip from each of four fitting parents and two selection parents, across two known labels. It runs one seed for one epoch, evaluates the separate selection parents, builds four training references, reloads and checks inference/schema output. The isolated `smoke_*` artifacts cannot become the main release or consolidate real feedback. Its two-class score is a mechanics result, not a 61-class benchmark. Every run has its own ignored folder and saved configuration/report.

For a bounded preparation check of the main profile:

```bash
.venv/bin/python3 AI_system_v3/run.py prepare --limit 2
```

Limited preparation cannot satisfy the full-training coverage gate. Originals, earlier caches and experimental identities stay in place. Full preparation verifies the current protected external listing; drift blocks the run until a new audited version exists.

## Launch the complete initial training recipe

```bash
bash AI_system_v3/scripts/train.sh
```

This user-launched script runs audit, complete feature preparation, resumable three-seed fitting, training-only reference memory, empirical calibration and basic development evaluations. It does not open sealed final/OOD tests, evaluate the handpicked set or consolidate feedback. It does not install packages or change CUDA Torch. If dependencies are missing, inspect `AI_system_v3/requirements.txt` and preserve the existing CUDA build.

Individual commands:

```bash
.venv/bin/python3 AI_system_v3/run.py prepare --all
.venv/bin/python3 AI_system_v3/run.py train --all --resume
.venv/bin/python3 AI_system_v3/run.py memory
.venv/bin/python3 AI_system_v3/run.py calibrate
.venv/bin/python3 AI_system_v3/run.py evaluate --role selection --all
.venv/bin/python3 AI_system_v3/run.py evaluate --role calibration_fit --all
.venv/bin/python3 AI_system_v3/run.py evaluate --role development_unknown --all
```

Evaluation requires explicit `--all` or `--limit N`. Only the three development roles are accepted. Unknown identities stay outside known-class denominators; failures stay in their appropriate denominators. Calibration is a fitted-temperature development diagnostic, with no conformal-coverage or accepted-identity guarantee. There are no independent policy-validation/release-audit groups in the imported snapshot, so acceptance remains disabled after training.

Completed runs reject setting/source changes rather than overwriting weights. For another experiment copy `configs/system.json`, choose a new `version` and `artifact_root`, and pass `--config /path/to/new.json` before the subcommand. A changed encoder/library/device profile cannot silently reuse the old numerical protocol. The admitted adapter currently requires CUDA-compatible shared MERT features, 30-second windows and 15-second stride.

## What training actually fits

The 61-class hierarchy has **18,648,046 custom parameters** per seed. The initial encoder is frozen. Default fitting: AdamW, LR 3e-4, weight decay 0.01, 10% warmup/cosine decay, 100 epochs maximum, patience 15, seeds 2026/2027/2028, gradient clip 1, BF16 on CUDA.

The workstation profile uses two parent groups per microbatch and accumulation to 32 groups. At most two assets per parent rotate deterministically across epochs; each training asset samples up to eight chronological contexts. Local-transformer gradient checkpointing bounds activation storage. Evaluation and inference use complete valid performances and all assets of each parent group. Very large parent bags/full-run throughput have not been benchmarked; record any new batch/profile changes under a new version.

Whole-performance/group labels supervise aggregate logits. Class-balanced loss and valid different-parent contrastive positives are used; a microbatch without such positives has zero contrastive loss. A masked temporal feature view supplies consistency loss. Reviewed optional section/role/boundary/rhythm/quality targets use task masks. Missing annotation is not negative annotation. Raw waveform EQ/stretch and encoder adapters remain later experiments, not silently enabled design settings.

Checkpointing is at epoch boundaries: `last.pt` includes model, optimizer and random states; `best.pt` is the earliest best selection result. A process interruption can lose work since the last epoch, but verified feature caches are reusable. An operation lock precedes run metadata/roster/weight mutations. Fitting refuses incomplete feature coverage, source drift, corrupted payloads and illegal role changes.

## Optional reviewed task labels

The initial runtime sets `reviewed_annotations: null`. Therefore section, role, rhythm and quality heads are unavailable in served results. The existence of their parameters does not establish a detector. No independent pitch/Sa reference was supplied during this build.

For a new version, provide an independently reviewed JSON manifest and its SHA-256 in `reviewed_annotations` / `reviewed_annotations_sha256`. Example shape:

```json
{
  "registry_identity": "identity from the V3 audit",
  "entries": [{
    "inventory_id": "an eligible fit or selection asset ID",
    "kind": "section",
    "label": "alap",
    "start_s": 0.0,
    "end_s": 12.0,
    "reviewed": true,
    "reviewer": "named reviewer",
    "reference_type": "independent_human"
  }]
}
```

Other kinds: `role` (runtime role label), `boundary` (`phrase`/`section`), `rhythm` (`beat`, `sam`, `pulse`, `log_tempo`, `log_density`, `tempo_valid`) and `quality` (runtime quality labels). Non-section records also need numeric `value`; binary/quality targets must lie in [0,1]. Tempo/density values are logarithmic. Supply explicitly reviewed negative spans where required. Task labels from protected roles are refused. At least two fitting parents are required before a trained task is exposed as an automatic estimate. Independent task validation is still needed; named theka/lehra output and learned phrase-boundary use remain gated.

## Novelty and discovery

After the main model and feature coverage exist, a separate explicit campaign fits the novelty ranking:

```bash
.venv/bin/python3 AI_system_v3/run.py train-novelty --all
```

This is expensive: three fit-only concept folds, each with the configured ensemble. Each fold uses distinct fit, inner-selection and query parents. Withheld query identities never fit that fold's head. The resulting four-feature logistic detector is a ranking diagnostic bound to the target release and feature protocol; it supplies no calibrated new-raag probability or automatic concept promotion. The campaign was not run in this build.

After analysing an independent eligible recording, explicit storage opt-in can add it to the unfamiliar-pattern review queue:

```bash
.venv/bin/python3 AI_system_v3/run.py observe --analysis-id ANALYSIS_ID --authorise-storage
.venv/bin/python3 AI_system_v3/run.py discover
.venv/bin/python3 AI_system_v3/run.py discover --experimental-cutoff 0.9
```

The last value is an explicit experimental graph cutoff, not a recommended/calibrated threshold. Without one, the command returns a review queue. Fingerprint screening, parent deduplication and release matching apply before grouping. Components remain provisional; reviewed artist diversity and stability-based promotion are not established. Protected material cannot enter this queue.

## Local application and LLM

```bash
.venv/bin/python3 AI_system_v3/run.py serve
```

Open `http://127.0.0.1:8767`. Before full training the Studio truthfully shows “No trained V3 release”; it can still inspect automatic pitch evidence. Saved analyses, playback, a seekable pitch plot, candidate ranking, JSON export, questions, staged feedback and release controls are available. V1/V2 ports remain unchanged.

The local LLM client connects only when explicitly requested. A deterministic report remains available when the endpoint is absent. On appropriately provisioned hardware, install a compatible vLLM in an **isolated environment**, then run:

```bash
bash AI_system_v3/scripts/serve_llm.sh /path/to/isolated-llm-env/bin/python
```

This launcher pins Qwen3-32B's revision, local port 8768, BF16, 16K context and Hermes tool parsing. The [official Qwen deployment guide](https://qwen.readthedocs.io/en/stable/deployment/vllm.html) documents the tool flags. It may download approximately 61 GiB of weights when the user runs it; it was not invoked during verification. The observed workstation GPU is a 12-GiB RTX 4070, which cannot host this BF16 profile. Use the planned larger hardware; do not replace root Torch or silently substitute a smaller model. The serving-library lock and actual model-output quality require that separate deployment check.

Feedback stays opt-in. Consolidation requires a complete non-smoke base model, a named reviewer, explicit authorisation, source/fingerprint checks, full old-data replay, distillation, recalibration and development regression. Active release changes are SQLite transactions. No real feedback was consolidated during this build. See [implementation status](implementation.md).
