# Protected full retrieval run

The user authorised dependency installation and the complete CUDA development/external-validation sequence on 28 November 2026. This fits reference memory; MERT remains frozen. No gradient updates, epochs, new CNN or encoder fine-tuning occur.

From the repository root:

```bash
bash AI_system/scripts/run_handpicked_retrieval.sh
```

The launcher uses `.venv/bin/python3`, installs `AI_system/requirements.txt`, checks packages/CUDA, runs focused tests and executes dependent phases sequentially. It stops on errors and reuses completed versioned outputs. Do not run two copies simultaneously. It preserves the installed pinned CUDA Torch build; unavailable CUDA is an error for this approved full run.

## Roles and protection

`configs/handpicked_v2.json` controls the external folder, seven explicit label mappings, CPU worker bounds and versioned output paths. `configs/retrieval_handpicked_v2.json` binds the original frozen stage, scoped feature protocol and SHA-checked `protection.json`. Do not edit these after publication; use a new version for changed audio/settings.

All 20 files in `data/test_ver1_handpicked/` remain evaluation-only. Full decoding, checksums and tiled Chromaprint passage comparisons found 26 cross-source candidate pairs touching six source parent/duplicate groups. The six matching groups are quarantined from fitting and internal setting selection. A subsequent strict artist guard found two additional Saraga validation recordings with empty expanded credits but a principal artist shared with training. Version 2 also quarantines those two validation groups (eight excluded groups total), without adding them to learning. Version 1 and its failed validation log are preserved. The v2 audit references the original frozen fingerprint audit rather than decoding/copying originals again. No within-handpicked candidate duplicate pairs were found. The reference join now unions explicit principal-artist MBIDs with expanded credits, and the index identity binds the catalogue source code. Original files, symlinks and frozen stage metadata are unchanged. No retained credited/principal Saraga artist crosses experiment roles after this correction. Fingerprinting is heuristic and does not prove independence; performer identities are unresolved for the external files. All seven supplied concepts remain represented under both training policies.

The corrected post-protection development union is 9,138 windows. All eligible training classes are retained, not just the seven external labels. Primary uses strict Saraga eligibility; combined adds eligible HF data and is exploratory because its performers are unknown. Handpicked labels are read by evaluation after retrieval, never supplied to search. Existing final-test and OOD splits are not queried by this sequence.

## Computation and selection

One frozen MERT encoder runs on RTX 4070; the existing 24-kHz waveform handling, 30-second windows/15-second stride, validity masks, attenuation-only gain and layer pooling are unchanged. Extraction remains at batch one to preserve the pinned feature protocol. A single compression writer overlaps GPU encoding with at most three pending features. Four audit workers and eight BLAS/OpenMP threads bound CPU use. This is bounded streaming, not loading full token arrays for the corpus into RAM. Disk reserve and per-namespace quota still apply.

The two immutable exact-cosine indexes contain training summaries only. Internal validation compares k in {1,3,5}, selecting macro-F1, then balanced accuracy, then smaller k. Both selections bind validation report, settings, index and scoring code before either external evaluation starts. Do not adjust settings using handpicked results in this version.

External full performances are encoded once into a separate evaluation-only cache, shared between the two frozen indexes. Window votes come from distinct parent/duplicate groups. Full-performance scores are real-duration-weighted means of successful window vote support. Scores are comparative, not calibrated probabilities; overlapping windows are correlated. There is no unknown-rejection or named musical-feature reasoning yet.

## Outputs and resume

- `artifacts/runs/retrieval_handpicked_v2/`: pip/test/audit/extraction/index/validation/external logs and environment metadata.
- `artifacts/handpicked/handpicked_v2/`: immutable protection audit, benchmark, development extraction/coverage and separate external feature cache.
- `artifacts/retrieval/retrieval_handpicked_v2/{primary,combined}/`: immutable full index, validation report and frozen selection.
- `artifacts/handpicked/handpicked_v2/{primary,combined}/`: one JSON and PNG per performance, `song_predictions.csv`, `window_scores.csv`, `confusion_songs.png`, `report.json` and checksummed `COMPLETE`.

Per-performance JSON preserves rankings, failed-window reasons, times and retrieved reference provenance. All-class window CSV uses zero for classes receiving no neighbour vote and empty fields for failed windows. Plots display leading candidates plus truth without restricting the searched classes. Truth is a user-supplied performance annotation, not a verified per-window annotation. Windows cannot be treated as independent tests.

A completed run validates existing identity before reuse. A killed writer may leave `.writer.lock`; verify the writer is gone before removing a stale lock. Missing/corrupt features or changed frozen identities fail. Resume cannot silently replace immutable indexes or retune an existing selection. A later larger external set requires a new audited version.

The handpicked recordings were used in historical STFT exploration, so these measurements are external development validation, not a pristine blind benchmark. The original strict known-class final test has only one recording; more independent performers and externally verified labels are still needed.

The original 9,362-window extraction took 802.19 seconds with zero failures; the corrected 9,138-window development selection reused all its features in 18.91 seconds. The removed 224 validation windows remain historical cached artifacts, never references. The strict internal closed-set denominator is now six groups, not eight. Current tests: 36 passed. Final run measurements are recorded in `play_tmp/records/full_retrieval_run.json`.

## Completed measurements

The corrected full run completed: internal top-1 primary 0/6, combined 3/57; handpicked top-1 4/20 for each, top-3 7/20 primary and 5/20 combined. All 2,567 external windows succeeded. These are weak retrieval baselines, not reliable raag recognition. 40 performance images, two confusion images, JSON/CSV outputs and both checksummed completion markers were verified. See [full results and limitations](../architechture/14_full_retrieval_results.md) and `play_tmp/records/full_retrieval_run.json`. Original final/OOD sets remain sealed.
