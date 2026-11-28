# Review plan: full retrieval experiment + handpicked external validation

**Status: completed, 28 November 2026.** Active corrected configs are handpicked_v2/retrieval_handpicked_v2; see [measured results](../AI_system/architechture/14_full_retrieval_results.md). The user requested `.venv` installation and the full CUDA run. The adapter and protection hooks are implemented; current measured results belong in `running_record.md`. The text below retains the original reviewed plan. No bulk work ran during the earlier planning step.

Resume the implemented sequence with `bash AI_system/scripts/run_handpicked_retrieval.sh`. It installs pinned requirements, requires CUDA, runs tests, verifies the frozen audit, reuses completed features/indexes, freezes internal choices before external queries, and stops on errors. Do not run a second copy while extraction is active.

## What this run will and will not train

MERT stays frozen. We will extract numerical features, build labelled reference memory from eligible training passages, and choose a neighbour count using internal validation. There is no gradient training, new CNN, epoch count or encoder fine-tuning in this run.

Handpicked recordings and excerpts of those same performances must not enter reference memory, setting selection, learned transforms or learning updates. They are a separate external validation set. Their folder names provide user-supplied performance-level annotations and never enter the audio query function.

## 1. Inspected inputs

### Existing frozen sources

- Coherent view: `data/AI_sys`, referenced through completed `stage1_v1` manifests.
- Development train/validation union: **9,382 indexed windows before new overlap exclusions**.
- Reference eligibility, labels and primary/combined splits already exist. No relabelling or random chunk splits are planned.
- Existing protected test/OOD sets remain sealed in this run. We will not run the original final-test evaluator just because the new handpicked evaluation is authorised.

### Added external validation

Root: `data/test_ver1_handpicked/`, scanned recursively and referenced in place.

| Folder | User-provided performance label | Current canonical identity spelling | Files |
|---|---|---|---:|
| bhairavi | Bhairavi | Bhairabi | 2 |
| jog | Jog | Jog | 2 |
| lalit | Lalit | Lalat | 2 |
| marwa | Marwa | Marwa | 3 |
| miyan_malhar | Miyan Malhar | Miya malhar | 5 |
| sree | Shree | Shree | 3 |
| todi | Todi | Todi | 3 |

Measured from file listings/ffprobe headers only: **20 files, 10.7448 hours**. All passed header probing; 19 report MP3 and one reports Opus despite its `.mp3` name. Decode with FFmpeg as-is; do not rename/transcode/copy originals. Approximately **2,567 windows** are expected from header durations; exact decoded sample counts will determine the actual number.

All seven labels currently have reference concepts in both planned training experiments. We must check that again after duplicate exclusions. Folder labels are user-supplied annotations, not independently verified interval-level musicological truth. Intros/silence/accompaniment may not be valid evidence for a window-level raag label even when the performance-level label is correct.

These recordings have been inspected in earlier STFT trials, so describe them as **handpicked external validation**, not a pristine blind final test.

## 2. Implement the small missing external-evaluation adapter first

The extraction/index/query modules exist, but the current evaluator only accepts frozen stage assets. We must not pretend it already supports this extra folder as an audited batch benchmark.

Before the long run, add:

- `configs/handpicked.json`: source root, explicit label-to-concept mapping, evaluation-only role, output version, CUDA requirement, benchmark scope and overlap-audit identity.
- `evaluation/handpicked.py`: audit, protected development extraction wrapper, and batch external-query/report commands. Reuse the existing decoder, frozen encoder, FeatureCache, exact index, search, aggregation and metric functions.
- Small index/evaluator hooks for a checksummed external-protection overlay: groups excluded from reference fitting and internal setting-selection queries. Include the overlay hash in index and selection identities.
- Tests that external assets/aliases never become training references; duplicate-linked source material is excluded; folder truth is not passed into prediction; external selection cannot alter frozen k; failures and unsupported classes remain visible.

Keep frozen stage files, raw data, existing scientific preprocessing and model weights unchanged. The protection is a **new versioned experiment overlay**, not an undocumented rewrite of `stage1_v1`. Prefer adding orchestration outside the extraction dependencies so the current scoped feature protocol remains reusable. If an extraction dependency actually must change, explicitly repin the new protocol before any bulk work and retain the old namespace as historical.

## 3. Audit and protect the handpicked performances before extraction

For every external file record identity, checksum, decoded technical metadata, exact sample count, folder annotation, codec, source path and `data_role=evaluation_only`.

Check:

1. Exact file/decoded-audio duplicates within the handpicked set and against the existing registry.
2. Short excerpts from the existing HF corpus inside these long external recordings, and the reverse direction where applicable.
3. Possible repeated performances uploaded under different video IDs, including candidate duplicates within the external set.
4. Metadata performer overlap where identities can be established; filenames remain hints, not authoritative artist identities.

**Important implementation detail:** a whole long recording cannot simply be used as the short query to the existing subclip matcher. Use shorter-to-longer matching and/or overlapping fingerprint segments, preserving offsets. Require multiple consistent passage matches where possible. Audio fingerprints are candidate evidence, not a perfect certificate of independence.

For every suspected overlapping source performance, conservatively exclude its entire parent/duplicate evidence component from **reference fitting and internal hyperparameter selection**. This includes source-training or source-validation excerpts of a handpicked performance. Retain all files and record why each exclusion occurred. Also report overlaps with existing protected tests, without using those tests to choose settings.

If exclusions remove all usable references for an intended known class, or reveal conflicting labels, stop with a coverage/review report. Do not fix coverage by inserting handpicked audio into training. Freeze the external file list, labels, checksums and protection overlay before proceeding. New/changed external files require a new audit version.

## 4. Preflight and representative benchmark

- Run tests, integrity checks and the bounded integration check with the new overlay.
- Verify the selected feature protocol and stage/model/source hashes.
- Require the RTX 4070 for full feature extraction and external encoding. Halt if CUDA is unavailable; do not accidentally launch a full CPU run.
- Search/indexing remains CPU NumPy; no fine-tuning or additional large model.
- One encoder process, batch one, sequential bounded audio buffers. Do not start competing CUDA extractors or load an LLM.
- Preserve the 10-GiB free-disk reserve and 50-GiB per-protocol cache quota; check total combined cache/output space too.
- Benchmark a small representative selection of long Saraga windows and short HF excerpts, report measured speed/storage, then project a range. Do not infer full runtime from one warm forward pass.

Current disk has about 112 GiB free (112 GB-class filesystem display, exact bytes will be checked again). Nominal uncompressed arrays are about 28.1 GiB for the pre-exclusion development union, plus at most roughly 7.7 GiB if retaining full token/trajectory arrays for all external windows. Compression, exclusions and exact lengths change these numbers. Keep enough space for logs/indexes and do not delete raw data to meet a quota.

## 5. Extract development features and build indexes

Use only the approved development selection after protection-overlay exclusions. Extract it once; shared primary/combined content reuses the same feature keys. The extraction wrapper must keep durable run/receipt coverage and resume cleanly.

Then build two **separate** indexes:

- **Primary:** eligible strict Saraga training only.
- **Combined:** eligible mixed-source training; explicitly exploratory because HF artist identities remain unknown.

Each index contains training summaries/metadata only. Validation is a query set. Handpicked audio is not part of either index, training selection, threshold calibration or retrieval reference library.

Verify every requested feature has a completed usable/insufficient-audio status. Missing/corrupt entries stop the build. Recheck overlap exclusions, label support, reference counts and hashes before publishing an immutable full index. Reference diversity is by parent/duplicate evidence group, not the broad musician split component.

## 6. Internal validation, then freeze

Evaluate **only internal validation** with the predeclared `k={1,3,5}`. Use known scopes for closed-set metrics, report incidental unseen classes separately, and keep artist/split limitations visible.

Report accuracy, macro-F1, balanced accuracy, top-3 label recall, retrieval relevance/MRR, no-prediction coverage, baselines and duplicate-linked parent-group uncertainty. Inspect failures/coverage. Select k by the existing rule: macro-F1, then balanced accuracy, then smaller k. Freeze each index/config/protection-overlay/scoring identity and its selection before opening handpicked retrieval outputs.

The primary strict test has only one known-class recording. This is not repaired by a high validation score or by thousands of windows.

## 7. Handpicked external validation after freeze

Query the 20 full performances with both frozen indexes, using each experiment's internally selected k. Load the encoder once per batch; reuse external evaluation features between indexes where compatible. Store external features/results under a separate evaluation-only artifact root. Never append them to training catalogues or learn from their labels/corrections in this run.

Prediction receives only audio plus the frozen index/config. The evaluator reads folder truth afterward. Score against **all supported reference classes**: do not restrict the candidate list to the seven handpicked folders, which would make the task artificially easier.

Outputs:

- Per file: original/canonical truth, overall retrieved ranking, correct-label rank, top references and timestamps, complete comparative-score timeline, usable/failed window counts and coverage.
- Per-song top-1/top-3, macro-F1, balanced accuracy and confusion, with explicit denominator/support. One full performance is the basic test sample.
- Separate duplicate-linked external group summary and group-bootstrap intervals where support permits. Repeated excerpts/windows do not increase independent N.
- Per-raag results for the seven supplied labels; inference can still predict another supported raag. A compact confusion display may show supported truth rows and observed prediction columns without narrowing prediction itself.
- Window-level rankings/confusion only as correlated, weakly labelled diagnostics. Do not present a few thousand chunks as independent full-song tests.
- One image per performance with title/truth/prediction, timeline and overall ranking; JSON/CSV preserve every class score. For readability the image can show leading candidates plus the correct label, clearly stating that display selection does not restrict inference.

Raw retrieval does not yet implement calibrated unknown rejection or named musical-feature explanations. Call scores comparative support, not probability. No references/insufficient audio is an explicit failure/no-prediction outcome, not evidence that a raag is unknown. Report attempted, valid, usable and failed files separately; do not silently drop difficult recordings to improve accuracy.

Do not use handpicked results to change k, layer choice, aliases, weights, feature rules or the index in the same run. Later learning from these recordings would require a separate explicitly authorised, versioned role change and fresh independent evaluation material.

## 8. Commands for the reviewed run

The adapter/config/protection-overlay support is now implemented and tested. The launcher above executes these phases, including pip installation. The detailed commands below preserve the review sequence; do not rerun a frozen validation command manually.

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
source .venv/bin/activate
export PYTHONPATH="$PWD/AI_system/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p AI_system/artifacts/runs/retrieval_handpicked_v1

# Existing preflight checks:
python3 -m pytest -q AI_system/tests
python3 -m pip check
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA required'; print(torch.cuda.get_device_name(0))"

# NEW adapter: audit/overlap protection and frozen experiment-overlay config.
python3 -u -m ragsense.evaluation.handpicked audit \
  --config AI_system/configs/handpicked.json \
  > AI_system/artifacts/runs/retrieval_handpicked_v1/audit.log 2>&1

# NEW wrapper: benchmark representative windows, then extract approved
# train/validation union only, respecting the audited exclusion overlay.
python3 -u -m ragsense.evaluation.handpicked extract-development \
  --config AI_system/configs/handpicked.json --all \
  > AI_system/artifacts/runs/retrieval_handpicked_v1/extraction.log 2>&1

# EXISTING modules with new validated protection-overlay support/config:
python3 -m ragsense.retrieval.index \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment primary
python3 -m ragsense.retrieval.index \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment combined

python3 -m ragsense.evaluation.retrieval \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment primary --split validation
python3 -m ragsense.evaluation.retrieval \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment combined --split validation

# After validation coverage/review, freeze the predeclared selection rule:
python3 -m ragsense.evaluation.retrieval \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment primary --split validation --freeze
python3 -m ragsense.evaluation.retrieval \
  --config AI_system/configs/retrieval_handpicked_v1.json --experiment combined --split validation --freeze

# NEW adapter: evaluate-only full-performance queries with frozen choices.
python3 -u -m ragsense.evaluation.handpicked evaluate \
  --config AI_system/configs/handpicked.json --experiment primary \
  > AI_system/artifacts/runs/retrieval_handpicked_v1/handpicked_primary.log 2>&1
python3 -u -m ragsense.evaluation.handpicked evaluate \
  --config AI_system/configs/handpicked.json --experiment combined \
  > AI_system/artifacts/runs/retrieval_handpicked_v1/handpicked_combined.log 2>&1
```

Run dependent steps sequentially and stop on the first failure. A background sequential launcher can be supplied after the adapter interface is finalised; it must not continue after a failed audit, extraction or index build. No automatic reconfiguration, source cleanup, calibration on handpicked data or fallback to CPU.

## Review checkpoints and stop conditions

1. Audit frozen: labels/identities/exclusions and remaining class support are explicit.
2. Benchmark/preflight passed: CUDA, disk and protocol suitable; measured progress estimates recorded.
3. Extraction/index complete: expected/usable/failed counts reconciled and every reference eligible.
4. Internal validation reviewed/frozen before external model outputs.
5. External report complete: all 20 attempted files accounted for, no learning/index mutation and all limitations included.

Stop for source/hash drift, ambiguous label mapping, decode failure requiring investigation, unresolved overlap that defeats class coverage, reference leakage, missing features, corrupt caches, NaNs, quota exhaustion, unavailable CUDA or a frozen-choice mismatch. Preserve progress; explain the issue rather than silently changing the experiment.

Deliverable locations: `AI_system/artifacts/runs/retrieval_handpicked_v1/` for logs/manifests, separate versioned retrieval/evaluation artifact roots for indexes/results, `AI_system/docs/` for finalised run instructions, `AI_system/architechture/` for decisions/findings, and `play_tmp/running_record.md` plus `play_tmp/records/` for the running review record.
