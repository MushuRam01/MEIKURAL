# V3 master campaign and local Studio

Profile **003** keeps the original V3 acoustic/melody/rhythm hierarchy. It does not replace V3 with the proposed scratch CNN encoder. The changed LLM component investigates the learned space through typed Python tools. All scores and musical estimates remain experimental until measured on independent recordings.

## Commands

From `/home/mushu-cislab/GitHub/MEIKURAL`:

```bash
# Preview the campaign without training.
.venv/bin/python3 AI_system_v3/scripts/master.py

# Launch the full campaign. Rerun this same command to resume.
bash AI_system_v3/scripts/master.sh

# After it completes, launch the interface and local Qwen together.
bash AI_system_v3/scripts/studio.sh
```

Open **http://127.0.0.1:8767**. Keep the Studio terminal running. Stop Studio before training so it does not compete for GPU memory. No full master campaign was launched during implementation; only bounded verification was authorised and run as preparation.

`train.sh` and `complete_pipeline.sh` now delegate to the same master launcher. The older pilot is not a prerequisite. Normal launch does not delete existing results. An interrupted epoch resumes from its previous epoch checkpoint; completed master stages are journaled and skipped. Modified source/configuration/launcher identities require a new campaign version.

## What the master command runs

| Stage | Work |
|---|---|
| Preflight | Check CUDA, frozen registry, protected external listing and contrastive support |
| Local model preparation | Download or verify pinned Qwen weights; no language-model fine-tuning |
| Frozen-encoder preparation | Verify/reuse all 1,802 feature receipts |
| Control | Frozen-MERT prototype development evaluation |
| Hierarchy | Three seeds, up to 60 epochs each, frozen MERT; separate selection parents |
| Adapter preparation | Versioned raw-waveform-compatible feature protocol |
| Adapter fine-tuning | Warm-start each corresponding hierarchy seed; real last-four-layer query/value MERT LoRA, up to 15 epochs each |
| Reference memory | Complete fitted-parent reference vectors; no evaluation examples |
| Calibration and evaluation | Fit temperature on its role and report selection performance |
| Passage memory | Timestamped training-only passage vectors from the first seed |
| Novelty | Three fit-only class-withheld folds, one seed/up to ten epochs each, then logistic novelty ranking |
| Policy | Fit on policy roles; assess on separate sparse audit roles |
| Optional task audit | Assess reviewed labels if supplied; otherwise write explicit unavailable status and worklist |
| External development | Evaluate the existing protected handpicked performances after decisions are frozen |
| LLM evaluation | Start the actual local service and check tool use/evidence/decision preservation on development examples |

The master process stops on command failures. It also refuses to finish if every local LLM evaluation falls back. Some successful automated explanations do not establish human-reviewed musical grounding.

The final adapter profile is generated under `artifacts/raag_v3_003_lora_warm/config.json`. `artifacts/raag_v3_003/master/active_config.json` binds its path/checksum, and Studio uses it after the campaign completes. It does not serve the frozen warm-start model by accident.

## Training changes after the failed pilot

- Normalize the three projected stream scales before fusion; start modality offsets at standard deviation 0.02 and the gate at equal available-stream weights. Architecture width/depth and parameter counts are retained.
- Normalize inverse-parent-frequency class weights to unit expected weight under uniform fitting-parent sampling. This preserves class balance while avoiding an unintentionally weakened classification objective.
- Accumulate four-parent positive/negative contrastive batches to eight parents per optimizer update. Contrastive weight is 0.1; masked consistency is 0.02. Classification remains primary.
- Log classification loss, contrastive activity, sampled training accuracy and optimizer update counts. Resolve tied selection accuracy/recall using selection negative log likelihood rather than automatically keeping epoch one.
- Use one canonical seed for embedding geometry. Independent seeds have unaligned axes; logits are ensembled, vectors are not averaged across seeds.

Seeds are 2026/2027/2028. AdamW hierarchy LR is 3e-4, adapter LR 1e-5, weight decay 0.01, clip norm 1, label smoothing 0.05, ten-percent warmup/cosine schedule and BF16 on CUDA. Hierarchy patience is 12; adapter patience is six. Training uses rotating assets and bounded chronological contexts; scoring uses complete performances.

## Data and learning boundaries

All **61 fitting concepts / 332 fitting parent groups / 1,450 fitting assets** remain present. The full admitted registry has 1,802 assets. Selection, temperature, policy, audit and unknown-development roles are preserved from overlay 002; no final/OOD/handpicked examples enter fitting or reference memory. HF performer identities remain unresolved, so this is an exploratory combined experiment.

Reference passage entries retain asset ID, parent group, timestamp, label, checksum, feature protocol and encoder release. Neighbour retrieval excludes the query checksum and parent and returns distinct reference parents. The full performance and passage geometries are identified separately; a passage comparison uses passage references.

Feedback is staged and reversible. Existing opt-in consolidation, replay, regression, activation and rollback paths remain. Adding a correction is not an immediate model update or permission to learn protected recordings.

## Local language model

Runtime model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, NF4/double quantization and BF16 compute. The local service is **http://127.0.0.1:8768** with an 8K context and one generation at a time. Snapshot files are checksummed; serving uses offline local files. We installed `bitsandbytes==0.48.2` and `accelerate==1.10.1` without replacing CUDA Torch. No vLLM or separate 32B deployment is needed.

The pretrained LLM is system prompted; it does not require training alongside the audio model. Actual fine-tuning would need reviewed tool/explanation traces, which are not available. The original 32B design specification remains historical; the four-billion-parameter runtime is the workstation deployment decision. [Official model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

The text model receives structured tool data, not audio or image pixels. Spectrogram/PCA/coordinate tools provide images for the interface and numeric companions for the LLM. Do not describe this implementation as a VLM or an independently trained spectrogram reader.

Nine allowlisted tools cover summary, interval inspection, candidate comparisons, references, reviewed theory, unfamiliar groups, review questions, the authoritative decision, and geometry investigation. Geometry views include neighbours, trajectories, PCA, selected coordinate pairs and STFT statistics. There is no arbitrary Python/shell execution tool. Tool count can expand through reviewed implementations and schemas; each request has bounded calls/time/context.

The LLM chooses investigations and explains results. Python calculates vectors, distances and plots. The server attaches the unchanged decision; evidence-ID/numeric checks and repair/fallback constrain responses. Those checks cannot prove every semantic claim. PCA uses a bounded reference sample, reports explained variance and does not decide nearest neighbours; arbitrary embedding coordinates have no fixed musical meaning.

## Interface

Studio provides upload/progress/cancellation, saved analyses, playback, candidate rankings, pitch/Sa estimates, reference excerpts, interval investigations, plots, LLM questions, answer citations/tool traces and opt-in review/release controls. Unsupported tasks remain visibly unavailable.

No browser host was available during delivery. HTTP, PNG and static checks are distinct from visual browser verification.

## Files and monitoring

```bash
# Overall progress and the current stage.
cat AI_system_v3/artifacts/raag_v3_003/master/status.json

# Initial hierarchy progress; adapter logs are in the same folder.
tail -f AI_system_v3/artifacts/raag_v3_003/master/logs/hierarchy.log

# Snapshot and preparation checks only; no training.
.venv/bin/python3 AI_system_v3/run.py preflight
```

Models, checkpoints, large caches, uploads and local Qwen weights are ignored generated artifacts. The raw corpora and V1/V2/STFT remain in place. Old disposable V3 smoke/pilot weights and logs were removed after preserving [the failed pilot outcome](history/pilot_002_outcome.json); cleanup manifests live in `docs/history/`. Shared corpus features were preserved.

## Reference-memory GPU recovery

The first full master campaign completed hierarchy and adapter training, then ran out of GPU memory at reference-memory creation. The old command constructed `Engine` (loading an ensemble) before calling evaluation functions that loaded another ensemble. The public `run.py` entry now dispatches memory, calibration and evaluation directly, preserving the same active-release/configuration and role guards.

Inference commands also load verified weights into CPU storage and run one ensemble member at a time on CUDA, returning it to CPU afterward. This leaves room for local Qwen and long performance inputs. Forward computation remains on the configured CUDA backend; CPU storage is not CPU acoustic scoring. CPU/GPU transfers add time.

The repair changes entry-point deployment only. The frozen numerical package, master plan, model/roster/release files and all six fitted weights were preserved and verified. The master command resumes at memory and skips completed fitting. Recovery records live in `artifacts/raag_v3_003/master/recovery/`; the original failure log is retained. [Recovery checks](memory_recovery_003.json) include 133 passing tests and one real fitting-context comparison with zero tensor differences between resident and offloaded CUDA execution. This is a deployment check, not a new accuracy evaluation.

For the automatically resumed run:

```bash
tail -f AI_system_v3/artifacts/raag_v3_003/master/resume_dispatch.log
```

Do not start a second campaign while that process is running. The same `master.sh` remains the restart command if a process stops.

## Remaining scientific limits

No independently reviewed task manifest exists. Consequently aalap/section, theka/lehra, role, boundary, rhythm-target and quality-target heads cannot all be meaningfully supervised by this campaign. The code supports them; it does not fabricate their labels. The master writes an annotation worklist and unavailable reports. Automatic pitch/Sa remains experimental, not independent gold.

Sparse audit support may leave accepted identity disabled even after fitting; ranked candidates and neighbour evidence still work. A geometric transition is not by itself a verified raag transition. Neither a successful four-example memorisation check nor a completed campaign guarantees generalisation or measured active-learning benefit.
