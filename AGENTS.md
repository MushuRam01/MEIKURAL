# MEIKURAL agent instructions

- The current user-authorised rebuild lives under `AI_system_v2/`; preserve `AI_system/` as the first generation and shared frozen utilities. `STFT_trial/` is the unchanged historical CNN baseline; do not refactor it as part of new work.
- Raw corpus: `data/raw/saraga_hindustani/saraga1.5_hindustani`. Reference files in place. Never change, rename, clean, or duplicate originals during audits.
- Architectural decisions, inventory findings, unresolved assumptions, and block plans belong in `AI_system/architechture/` (intentional spelling). Implementation/deployment documentation belongs in `AI_system/docs/` after blocks are finalised.
- Re-runnable audit/maintenance scripts belong in `AI_system/audit_misc_tmp_scripts/`. Generated local artifacts and downloaded checkpoints belong in ignored `AI_system/artifacts/`.
- Record material autonomous decisions, exact verification results, and limitations in root `agent_log.md`. Proceed with routine authorised decisions; do not ask about each implementation choice.
- Use root `.venv/bin/python3`; `.ruff_cache` is not a virtual environment. Preserve the installed CUDA Torch build. Never expose `.env` contents or credentials in commands, logs, documentation, or output.
- Inventory all raags. Prefer explicit Saraga JSON UUID/MBID metadata over filename guesses. Missing labels, artist identities, and licences remain null or review items. No automatic musical annotation from titles.
- Deduplicate and split at recording/artist-group level before chunking. Test data must not enter fitting, calibration, retrieval memory, or learning unless explicitly reclassified and versioned.
- Freeze the initial encoder, pin model/code revisions and preprocessing, preserve valid-duration masks and chronological order. No full extraction or training unless authorised.
- Human feedback is staged and reversible. Model/memory updates require user-authorised consolidation, regression checks, and new versions. LLM explanations must use evidence; no raw-audio LLM classification.
- Run focused tests and bounded smoke checks. Never claim benchmark accuracy, leakage safety, or verified labels from a smoke test.

## Additional source and unified inventory

- Additional raw source: `data/raw/hindustani_raag_small/8011b282187167c37c17ea548280e39518674103/`, pinned Hugging Face dataset revision. Download individual MP3 files only, not duplicate Parquet audio payloads.
- `AI_system/configs/merge_sources.json` controls integration. Unified local registry: `AI_system/artifacts/registry/merged_v1/`. Preserve source split separately from experiment roles and splits.
- Group HF excerpts by parent YouTube video. Missing artist/absolute offsets remain null; chunk index does not establish continuous chronology. No artist-disjoint claim for unresolved artists.
- Preserve original labels and only merge exact normalised names or explicit approved aliases. Proposed spelling aliases remain review items. Broad Malhar/Sarang/Yaman labels must not silently become narrower Saraga concepts.
- Subclip fingerprint matches are review candidates; conservatively group their linked assets for leakage control. Protected-test status propagates to the entire connected group. No evaluation group can become learning/reference evidence through a different source or encode.
- Registry integration grants no model-fitting or reference-index eligibility until experiment splits and metadata review are finalised. Use supplied tonic annotations for diagnostics only.

## Coherent downstream dataset

- Canonical downstream dataset view: `data/AI_sys/<raag_folder>/<performance_folder>/`. Read `data/AI_sys/manifest.jsonl` and `_dataset.json`, not a union of this view and raw sources (which would count assets twice).
- This is a relative-symlink view, not an independent audio copy. Original `data/raw` trees must remain in place. Treat all linked files as read-only: writing through a symlink changes the original. Derived audio/features must go to separate artifact paths.
- Build/verify with `.venv/bin/python3 AI_system/audit_misc_tmp_scripts/build_dataset_view.py`; settings in `AI_system/configs/dataset_view.json`. Existing non-matching outputs are refused, not overwritten.
- Saraga folders contain original audio/recording sidecars; HF folders group all clips from one parent video and have generated `performance.json` metadata. Excerpt indices do not imply continuous full audio.
- `_unlabelled/` retains unlabelled recordings. Unapproved aliases remain distinct folder labels. Folder location does not grant training eligibility or override evaluation roles/leakage groups in metadata.

## Frozen first-stage pipeline

- Stage settings: `AI_system/configs/pipeline.json`. Run with `PYTHONPATH=AI_system/src .venv/bin/python3 -m ragsense.data.stage1`. Current frozen output: `AI_system/artifacts/pipeline/stage1_v1/`.
- Final labels and experiment eligibility come from completed stage `recordings.jsonl` and `chunks.jsonl`; original view folders/metadata remain unchanged historical source evidence. Ten configured spelling aliases are approved administrative normalisations, not expert musical verification. Broad/compound raags remain distinct.
- Primary benchmark excludes unknown-artist HF data and groups every credited Saraga musician plus parent/duplicate components. Combined benchmark is explicitly exploratory and not artist-disjoint for HF. Always retain the experiment name and `*_evaluation_scope`; unseen held-out classes cannot enter closed-set denominators.
- OOD validation identities: Durga/Deshkar (source training groups only). Final OOD identities: Charukeshi/DarbariKanada (all their episodes withheld). Original test clips remain protected, including reserved clips of calibration raags.
- The primary strict split has only one known-concept test recording; do not make broad generalisation claims. No automatic fallback to a chunk-random split.
- Audio decoder uses explicit arithmetic channel mean, continuous 24-kHz resampling, zero-start 30-second windows / 15-second stride and compact sample masks. Old FFmpeg default downmix drafts are not the active index.
- Content-addressed feature cache is implemented in `ragsense.features.cache`, with mandatory `--limit N` or explicit `--all`. Single writer, atomic NPZ/status, corruption rejection, disk quotas and masked padding. Full extraction/training remains user-launched. See `AI_system/docs/stage1.md`.

## Exact retrieval implementation

- Retrieval settings: `AI_system/configs/retrieval.json`; explicit feature protocol, separate primary/combined output versions. Do not edit frozen stage/encoder settings to tune retrieval.
- Extraction protocol hashes only actual extraction dependencies (shared utils, audio, encoder, cache), not the whole source tree. Cache run history and per-asset/window receipts must preserve reused-content provenance.
- Training-only indexes: `ragsense.retrieval.index`. No partial full index on missing feature coverage. Protected/validation/OOD episodes cannot enter reference memory.
- Query: `ragsense.retrieval.query`. Exact cosine and group vote support are comparative scores, not probabilities or named musical features. Exclude same source checksum/parent/duplicate group. Use duplicate-linked parent groups for voting; the broad musician split group must not collapse all 60 primary references.
- Evaluation: `ragsense.evaluation.retrieval`. Known metrics use known scopes and duplicate-linked parent units. Unknown HF artists and sparse primary support remain limitations. Validation freeze binds report/index/settings/scoring code; final runs require the frozen choice and cannot overwrite existing reports.
- The index in `artifacts/retrieval/smoke_*` remains a three-reference mechanics fixture. The user subsequently authorised the protected full retrieval run; use its separate `retrieval_handpicked_v1` artifacts and recorded completion status, never treat the smoke index as the full memory.
- Maintain docs/retrieval.md, architecture updates and `play_tmp/running_record.md` plus `play_tmp/records/` for current run evidence.

## Handpicked external validation protection

- `data/test_ver1_handpicked/` is user-labelled external validation, never a training/reference source by default. Current planning inventory has 20 recordings across seven folders. Keep source audio in place.
- Whole-performance folder labels are user-provided evaluation annotations; do not pass them into audio prediction or restrict candidate classes to those seven labels. Named artists from filenames remain unverified unless independently supported.
- Before a full retrieval run, audit short/long excerpt overlaps against both source corpora and exclude matching parent/duplicate components from reference fitting and internal setting selection with a new versioned experiment overlay. Do not rewrite stage1_v1 silently.
- Freeze k using internal validation before opening handpicked retrieval outputs. Preserve original protected final/OOD splits. Handpicked data was previously explored with STFT models, so it is external validation, not pristine blind testing.
- User authorised the full CUDA run on 28 November 2026. Adapter: `ragsense.evaluation.handpicked`; active config: `AI_system/configs/handpicked_v2.json`; resumable launcher: `bash AI_system/scripts/run_handpicked_retrieval.sh` (includes pinned pip installation). `retrieval_handpicked_v2.json` binds the checksummed protection overlay. New external files/settings require a new version; do not silently modify this run. Original stage final/OOD splits remain sealed.

- Full-run correction: two Saraga validation assets with empty expanded credits share their principal artist with training. `handpicked_v2` quarantines those validation groups, in addition to six fingerprint-related source groups; stage1_v1 remains historical and unchanged. Active strict known-validation support is six groups. Catalogue references union principal and expanded artist IDs; index identity includes catalogue source hash. Do not cite the original stage split as fully artist-disjoint without this corrective overlay.

- Completed full-run results: `AI_system/architechture/14_full_retrieval_results.md` and `play_tmp/records/full_retrieval_run.json`. Primary: 6,185 refs/39 classes/k=1; combined: 7,650 refs/61 classes/k=5. Internal known top-1 0/6 and 3/57; handpicked top-1 4/20 for each. 36 tests pass. These are weak retrieval baselines, not deployable raag accuracy. Both v2 runs are COMPLETE; no automatic fine-tuning or update from external labels.

## Current target-system design

- Current proposed target: `AI_system/architechture/16_target_ai_architecture.md`; readiness audit 15 and generated `architecture_readiness_v1.json`; short walkthrough `play_tmp/target_ai_system.md`. That design pass authorised ideation/read-only audits only. On 29 November the user explicitly authorised end-to-end implementation/cleanup and retraining; see the current implementation section below.
- Keep the completed retrieval experiments and extraction identities unchanged. Design adds small supervised concept models, verified melody/phrase evidence, duration-aware reasoning, calibrated abstention and user-authorised consolidation; an LLM is optional and never acoustic ground truth.
- Saraga phrase format is start, flag, duration, notes. Published flags 1/2 differ from common local flag 0 and fractional flags; preserve unknown flags for review. Approved training scan: 2,369 structurally valid phrase rows, one malformed phrase line and two section timing overruns. Do not rewrite originals or treat structural validity as musical correctness.
- Supplied Saraga pitch/tonic are automatically derived; use them as diagnostic/silver evidence, never independent gold or required inference inputs. PredominantPitchMelodia agreement with Melodia-derived annotations is not independent pitch validation. Require a reviewed development reference for a new pitch/Sa pilot.
- Future performer-disjoint split proposals must include principal-artist MBIDs alongside expanded credits, distinguish principal-only from all-credited policies and preserve sealed evaluations. New split/role snapshots need separate versions; sparse/unknown artists cannot be repaired by chunk-random splitting.


## Implemented current system — 29 November 2026

- Entry point: `.venv/bin/python3 AI_system/run.py`; active config: `AI_system/configs/system.json`; current base release: `AI_system/artifacts/system/system_v3/`. Root requirements delegates to the active AI dependency list. See `AI_system/README.md`, `AI_system/docs/system.md` and architecture 17. Historical STFT/raw/frozen stage/retrieval artifacts remain unchanged.
- Current models are CUDA-fitted parent/class-balanced ridge linear heads on frozen MERT features, not encoder fine-tunes. Final model/Python-source/package snapshots are versioned; v1 AdamW and v2 development ridge artifacts are historical. New model/decision settings require new versions; inference loads saved weights/scaler/labels and checks matching calibration/profile/protocol.
- Existing known validation groups are split into disjoint new selection/calibration roles: primary 2/4, combined 28/29. Source-learning-pool OOD validation (100 clips, 18 groups) was explicitly extracted for calibration; reserved original-test counterparts/final OOD sets remain sealed. No calibration/selection examples enter fitting/prototypes.
- Current handpicked leading-candidate top-1: primary 6/20, combined 4/20; both top-3 6/20. Zero failed windows out of 2,567 each. Primary has insufficient calibration support; combined abstains on all 20. Do not claim reliable recognition, calibrated universal unknown detection or significant improvement.
- Melody/Sa and five usable source-phrase contours out of an eight-reference pilot are experimental. No independent human pitch/Sa reference was supplied. Preserve unknown annotation flags/timing issues; no automatic nyas/pakad/ornament labels. Gold validation must be independently reviewed and cannot relabel derived Saraga tracks as truth. No bulk melody extraction before that gate.
- App: loopback-only Flask at 127.0.0.1:8765; one worker, raw-audio inference, plots/playback, template evidence and staged feedback. Learning defaults off. Consolidation is explicit per action, only raag-label feedback, reviewed feature/source integrity and fingerprint gates, fixed-control retraining, recalibration, development regression, atomic release, rollback/withdrawal. Primary benchmark is read-only for new learning until reviewed artist grouping exists. No real feedback was consolidated in the build.
- Protected folders/checksums/parents remain nonlearning across renames/re-encodes. External listing drift blocks admission/evaluation until a newly audited version. Different CPU/runtime feature protocols are disclosed and cannot silently join CUDA training memory. New concepts remain provisional; withheld concept identities cannot enter through ordinary feedback.
- Verification: 53 tests passed, complete permitted external reports, raw/cached CUDA equality, actual CPU inference, re-encoded protected-excerpt refusal and live HTTP/token/playback/export checks. Browser host unavailable; no interactive visual verification claimed. Source snapshots and old frozen identities checked. Optional LLM, validated fusion/grammar/film mixtures and measured active-learning benefit remain open research work.

## Second-generation rebuild — active application

- User explicitly authorised a new end-to-end implementation, training, presentation, commit and push in `AI_system_v2/` on 29 November2026. New work for this rebuild lives there; preserve `AI_system/` as the earlier system/shared immutable utilities and `STFT_trial/` as history. Root README now points to v2.
- Active entry: `.venv/bin/python3 AI_system_v2/run.py serve`, loopback port8766; slideshow `/presentation`. Settings `AI_system_v2/configs/system.json`, final base `raag_v2_003`. Data/raw/role protection rules still apply. Full preparation/training for this build was explicitly authorised, including experimental raw melody features, not promotion of silver pitch to gold.
- V2 imports corrected combined-development roles:332 training /28 selection /29 calibration /21 OOD-calibration groups,61 classes. Raw Melodia and octave-folded automatic tonic yield724 pitch/movement features per successful window; no supplied tonic/pitch or filename label enters prediction. Shared caches/reference sources are read in place.
- Three predeclared controls trained on CUDA; internal selection chose227,133-parameter pitch MLP. Final window aggregation is shared between selection/calibration/inference. Stable fitting-source snapshots and numeric payload checksums retained; initial001 and corrected002 runs remain historical. Relative derived-cache symlinks avoid duplication.
- Measured external development:11/20 top-1,15/20 top-3,2,567 usable windows/zero failures. Internal selection18/28 after temperature, calibration15/29. Training332/332 is not generalisation. HF artists unresolved; no blind, performer-independent, Bollywood or universal unknown claim. No supported whole-file identity passed current sparse calibration gates.
- V2 learning is explicit/opt-in: uncertain/diverse review suggestions, staged labels, provisional new concepts, shared conservative protected-source fingerprint screening, original-training replay, fixed model-family fitting, selection/calibration regression, checksummed episodes, atomic activation, rollback and withdrawal. No real user feedback consolidated during this build. Fixture mechanics are not proof of active-learning efficiency.
- Keep `AI_system_v2/docs/`, `AI_system_v2/architechture/` and root agent_log current. Artifacts/feedback/uploads/weights ignored. New files/settings/evaluation roles require a separately versioned run. Final/OOD tests remain sealed. Browser preview host was unavailable; HTTP/mechanics verification is distinct from visual QA.

## Third-generation architecture — design only

- On 29 November 2026 the user authorised end-to-end V3 architecture, detailed diagrams/parameters/documentation under `AI_system_v3/`, then commit and push. This design task launches no V3 training, extraction, feedback consolidation or final-test access. V2 remains the working application.
- Start at `AI_system_v3/README.md`; detailed proposed contracts live in its `architechture/`, `configs/`, `schemas/`, `diagrams/` and `references/` folders. Design config is explicitly not runnable. New V3 implementation belongs under V3, preserving earlier code, raw data and frozen experiments.
- Proposed direction: hierarchical acoustic/melody/rhythm perception, separate novelty/discovery/continual learning, local evidence-grounded Qwen coordinator with restricted read-only tools, deterministic decision authority and explicit versioned consolidation. Targets/defaults are not measured capabilities. New-source rights/access, reviewed annotations, actual runtime shapes/dependencies, thresholds and role feasibility remain implementation gates.
- Run `.venv/bin/python3 AI_system_v3/scripts/check_design.py` for design consistency. Generated V3 artifacts/weights/uploads/previews belong in ignored `AI_system_v3/artifacts/`. Tracked SVGs and DOT diagram sources are architecture deliverables. No model checkpoints or new corpora were acquired for this design.
