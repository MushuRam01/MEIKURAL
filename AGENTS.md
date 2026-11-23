# MEIKURAL agent instructions

- New AI-native work lives under `AI_system/`. `STFT_trial/` is the unchanged historical CNN baseline; do not refactor it as part of new work.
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
