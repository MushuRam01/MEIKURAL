# V3 prepared pipeline — profile 002

> Historical context. Use [the profile 003 master guide](master_003.md) for current commands. Old pilot weights/diagnostics were cleaned after preserving their outcome; the optional helper needs an existing compatible release.

The active reference is `configs/system.json`, version `raag_v3_002`. The original 001 settings are preserved in `configs/system_001.json`; the design documents remain the architectural reference. This version corrects the inactive contrastive recipe and prepares the downstream code paths. Full neural training is user-launched. Reviewed musical labels, new evaluation recordings and a separately provisioned LLM service remain inputs that code cannot manufacture.

## Start the prepared pilot

From repository root:

```bash
bash AI_system_v3/scripts/pilot.sh
```

The pilot is planned for **all 61 admitted fitting concepts and all 332 fitting parent groups**, with the complete existing role snapshot retained. Its 1,802-asset manifest includes 1,450 fitting assets; the rest remain in their existing selection/calibration/policy/audit/unknown roles. The launcher revalidates compatible prepared features and prepares the remaining assets, then fits one seed (2026) for three epochs, builds train-only reference memory, fits empirical temperature calibration and reports development metrics plus a frozen-MERT prototype control. The pilot is short in optimisation time, not restricted to a handful of raags. Sparse validation coverage is reported and never used to drop fitting concepts. The previous 206-asset/six-concept mechanics fixture remains historical; the new pilot is not yet fully prepared or trained.

The saved runtime is `AI_system_v3/artifacts/raag_v3_002_pilot_all_known/config.json`. Commands for preparation and training alone:

```bash
.venv/bin/python3 AI_system_v3/run.py plan-pilot --prepare
.venv/bin/python3 AI_system_v3/run.py --config AI_system_v3/artifacts/raag_v3_002_pilot_all_known/config.json preflight
.venv/bin/python3 AI_system_v3/run.py --config AI_system_v3/artifacts/raag_v3_002_pilot_all_known/config.json train --all --resume
```

No three-epoch pilot or full campaign was launched during preparation. Bounded one-epoch controls separately checked the actual training mechanics. Pilot/smoke releases cannot consolidate real feedback. The core pilot trains known-concept representations; novelty cross-fitting/policy evaluation and reviewed concept expansion remain explicit subsequent stages. The known head has no fixed 61-class architectural cap: its rows come from the admitted fitting roster. Unfamiliar material can remain provisional, and reviewed new concepts can expand that roster; open-world quality has not yet been established.

## Corrected contrastive training

Microbatches contain four distinct parent groups. The sampler covers every fitting parent each epoch and, where support exists, adds another parent of the same concept and a competing concept. Replayed parents are accounted for in the classification weights; singleton concepts retain classification/consistency supervision without fabricating a positive from their own clips. Parent IDs exclude same-parent contrastive comparisons. Gradient accumulation remains 32 groups; it is not used as a substitute for a contrastive comparison set.

Training refuses a requested contrastive recipe with no usable positive-and-negative batch and records `contrastive_loss`, active batches, scheduled groups and unique parent coverage per epoch. Tests require nonzero finite gradients for valid batches. A corrected real CUDA smoke produces a positive contrastive term. Dropout/optimizer/RNG checkpoints and original replay/distillation remain versioned.

## Full core training and comparisons

```bash
bash AI_system_v3/scripts/train.sh
```

This runs preflight, full preparation, the simple overlap-corrected frozen-MERT mean/prototype control, resumable fitting, train-only memory, calibration and known-class development evaluation. Full defaults remain three seeds/100 epochs maximum/patience 15. It does not acquire new packages, overwrite historical models, open final/OOD tests or consolidate feedback.

For a predeclared acoustic-only and melody/rhythm-only comparison, generate separately versioned one-seed configs:

```bash
.venv/bin/python3 AI_system_v3/run.py plan-ablations
```

The generated profiles use the same role snapshot. Disabling streams removes their influence on fusion; a test changes disabled inputs and verifies identical predictions. Candidate counts, top-1/top-3/top-5, macro recall, per-class support, confusion, prediction counts and failures are available. Model selection still uses internal known-class development evidence, not external folder labels.

## Data roles and canonical numerical protocol

Fitting stays at 332 parent groups/61 concepts. Source originals and V1/V2/frozen stage identities are unchanged. The separately pinned `configs/roles_002.json` partitions the previous calibration pool; it promotes no source to fitting:

| Role | Parent groups | Use |
|---|---:|---|
| fit | 332 | Weights, prototypes and reference memory |
| selection | 28 | Checkpoint/model selection |
| calibration_fit | 10 | Temperature fitting |
| policy_validation | 10 | Acceptance operating-point selection |
| release_audit | 9 | Frozen operating-policy audit |
| development_unknown | 7 | Reserved development diagnostics |
| unknown_policy | 7 | Unknown operating-point selection |
| unknown_audit | 7 | Frozen unknown audit |

These are sparse combined-development roles; HF artists remain unresolved. Unknown identities can overlap policy/audit roles while remaining absent from fitting. The sample sizes do not certify universal unknown recognition or deployment precision. Current support cannot meet the default 30 accepted-audit-group gate, so reliable identity acceptance remains unavailable even if training finishes.

All model scoring for memory, calibration, internal/external evaluation, policy and serving now uses the profile's **`evaluation_device`**, CUDA in 002. This avoids silently calibrating a CPU execution path and serving a different CUDA path. Unit fixtures explicitly use CPU. A changed numerical backend/config needs a new version. Frozen encoder extraction stays on its admitted CUDA protocol; the implemented audio clock is continuous 24-kHz arithmetic-mean decoding with nominal 25-Hz tokens. Supplied Saraga pitch/tonic is not an inference input. Melody/Sa remains automatic silver evidence, not independent gold.

Compatible pilot/main/ablation feature receipts share `AI_system_v3/artifacts/features_v2/`, protected by protocol/content identities and per-item locks. Frozen upstream MERT caches/contours are read in place. Newly derived contours live under the V3 cache, not under a disposable pilot directory. LoRA has a separate feature protocol, raw-waveform checks and no adapted-token cache masquerading as frozen features.

## Handpicked and future external evaluation

```bash
.venv/bin/python3 AI_system_v3/run.py freeze-handpicked
.venv/bin/python3 AI_system_v3/run.py evaluate-handpicked --limit 1
.venv/bin/python3 AI_system_v3/run.py evaluate-handpicked --all
```

This freezes the existing protection-backed 20-performance/seven-label manifest and scores entire parent performances. Prediction receives audio only; truth is joined afterward. Every model class stays available. Failures remain in denominators; concepts absent from the fitted roster stay outside known-class accuracy. Reports declare limited/smoke training, candidate count, source/model identities and prior exposure. Per-recording receipts are integrity-checked and resumable; existing conflicting reports are refused.

The old handpicked recordings are **external development validation**, previously explored in STFT/V1/V2. They remain nonlearning and cannot supply a pristine blind-test claim. Reserve your new test independently; do not use its predictions to choose settings and then report it as independent final testing.

For a future set, supply an explicit source config with user label mappings and a new version, V3 artifact `output_root`, V3 artifact `retrieval_run_config`, and the other fields of the existing `AI_system/configs/handpicked_v2.json` audit format. Never infer musical labels from titles. The commands are:

```bash
.venv/bin/python3 AI_system_v3/run.py audit-external --source-config /path/to/new_test_audit.json
.venv/bin/python3 AI_system_v3/run.py evaluate-handpicked --source-config /path/to/new_test_audit.json --all
```

Audit writes are restricted to V3 artifacts. Fingerprint overlaps not already excluded from this release block evaluation and require a newly protected training snapshot. Raw recordings stay in place. These conservative checks are not a certificate of artist independence.

## Using more source data after the new test arrives

The current pilot retains development controls. Once a **full development release** and your newly audited replacement test exist, the explicit refit planner can retire the old source-development roles:

```bash
.venv/bin/python3 AI_system_v3/run.py plan-refit \
  --from-release AI_system_v3/artifacts/raag_v3_002/models \
  --replacement-config /path/to/new_test_audit.json
```

It pins the replacement config/protection, screens for exposed/protected recordings, excludes replacement-test overlap components and creates a new role snapshot/config. The existing source development pool can then fit with fixed epochs chosen from the earlier internal histories. Prior development-unknown identities become known concepts in that new experiment; their old unknown metrics no longer apply. Original final/OOD recordings and old handpicked audio are not imported into fitting. This maximises the admitted source-development pool without silently treating every historical protected file as training data.

Run the generated config's `pipeline --stage core --execute`. Its core recipe is preparation, fixed-epoch fitting and reference memory: it performs no replacement-test prediction, checkpoint selection or calibration. All-data refit has no independent internal controls, so accepted identities and feedback consolidation stay disabled until separately supplied controls/calibration are versioned. Replacement test originals/checksums/parent components remain nonlearning across encodes and path changes. This planner cannot run yet because the replacement set and full development release do not exist.

## Optional real encoder fine-tuning

`configs/lora.json` enables actual query/value LoRA in the last four layers of the pinned MERT encoder: rank 8, alpha 16, dropout .05, **131,072 adapter parameters**, with a separate 1e-5 adapter LR. The frozen base remains verified/read-only and excluded from saved trainable checkpoints. Raw waveform windows flow through the adapted encoder; frozen cached tokens are not treated as adapted outputs. This is real backbone adaptation, not another head on frozen features.

```bash
.venv/bin/python3 AI_system_v3/run.py --config AI_system_v3/configs/lora.json pipeline --stage core
.venv/bin/python3 AI_system_v3/scripts/check_lora.py
.venv/bin/python3 AI_system_v3/run.py plan-lora --from-release AI_system_v3/artifacts/raag_v3_002/models
```

The first command only previews the recipe; append `--execute` to launch. The last creates a warm-start profile after the full frozen-head release exists; weights, class map and fitting parents are checked. The conservative LoRA profile uses one asset/group and two contexts/asset. It has separate artifacts/protocols and requires a resource pilot before a long campaign.

An actual CUDA check verifies finite nonzero adapter gradients, absent base gradients, small saved state and equal reloaded logits. It caught a pinned MERT rotary-cache precision issue: the V3 wrapper now initialises those transient angles in FP32 in both training and inference, without editing shared source or base weights. A separate actual one-epoch LoRA smoke exercises the trainer, references, evaluation and raw inference. Neither establishes musical accuracy. MuQ remains a separate unadmitted candidate.

## Novelty, decisions, reviewed musical tasks and LLM

```bash
.venv/bin/python3 AI_system_v3/run.py pipeline --stage open-world --execute
.venv/bin/python3 AI_system_v3/run.py annotation-worklist
.venv/bin/python3 AI_system_v3/run.py pipeline --stage tasks --execute
.venv/bin/python3 AI_system_v3/run.py pipeline --stage llm --execute
```

Open-world training runs three fit-only concept folds, each with its own ensemble and disjoint support/inner-selection/query parents. The logistic novelty ranker is followed by operating-point fitting on policy roles, then a separate frozen audit. Reports include AUROC, average precision, FPR at 95% TPR and conservative one-sided acceptance/false-accept bounds. Engine decisions check dependency identities and the audit certificate; sparse evidence cannot silently enable acceptance. Provisional unfamiliar candidates remain different from newly named raags.

The annotation worklist supplies opaque IDs, source durations, legal roles and required review fields. It creates **no gold targets**. Training accepts checksum-pinned independently reviewed section/role/boundary/rhythm/quality entries. Task evaluation masks unannotated regions, reports section confusion/recall, binary F1, continuous MAE, parent support and one-to-one boundary-event F1 at three seconds. Selection and release-audit reports are separate. Supported section/role labels require appropriate fitting-parent support; named theka/lehra outputs additionally require reviewed audit support and the configured F1 gate. Reviewed boundary supervision can enable the separate `phrase_mode: learned_experimental` trial; fixed five-second proposals remain the default.

Actual LLM evaluation queries three development analyses with ordinary, comparison and adversarial questions, checks evidence/decision preservation and records fallbacks. Human musical-support review remains null until performed. The local read-only tools can inspect existing activity/novelty evidence; unavailable tasks and unvalidated refinement stay unavailable. Start the pinned Qwen service separately using `scripts/serve_llm.sh` in an isolated environment on adequate hardware; the observed 12-GiB GPU cannot host its BF16 profile. No Qwen weights were downloaded.

Preview every command with `pipeline --stage all`; run them with `scripts/complete_pipeline.sh` when their inputs/hardware exist. Each executed command has a local log and pipeline journal. Unavailable supervision/service is reported as an unavailable capability, not a successful detector. No shell command enables learning from a conversation; consolidation still requires explicit reviewed admission, regression, recalibration and activation.

## Remaining inputs and scope

The all-concept pilot code/manifest are ready; the launcher performs the remaining feature preparation before training. Still needed for the broader musical system: independently reviewed task/pitch/Sa references, the new separate evaluation set, actual LLM hardware/service and experimental validation of recognition/novelty/retention/grounding. These are data and scientific-validation requirements, not assertions that training alone will deliver the target accuracy. See the historical bounded build checks in `pipeline_002_summary.json` and the current scope in `pilot_all_known.json`.
