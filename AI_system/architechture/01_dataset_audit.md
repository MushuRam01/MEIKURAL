# Saraga inventory: measured findings

Audited 2026-11-23. Root: `/home/mushu-cislab/GitHub/MEIKURAL/data/raw/saraga_hindustani/saraga1.5_hindustani`.
Audit manifest SHA-256: `8ce28f4df03b94f1dbafba978e5bc00c3f1f299d08a51667bf63473896613c50`.

## Corpus and media

- 108 audio recordings; 43.556966 hours; 3,956,076,186 audio bytes.
- 789 source files; 108 JSON sidecars; 561 annotation TXT files. The 11 extensionless files are filesystem metadata, not training examples.
- All 108 audio recordings passed complete FFmpeg decoding with `-xerror`, not just header inspection.
- Sample rates: {'44100': 101, '48000': 7}; channel counts: {'2': 108}. All audio is stereo MP3; preserve originals.
- Source size/mtime inventory was unchanged through the audit. Audio SHA-256, canonical decoded mono 11025-Hz PCM SHA-256, and full-recording Chromaprint are recorded.
- 18 recordings emitted decoder warnings despite successful completion; inspect `inventory/review_queue.csv` before treating warnings as corruption.
- 12 JSON durations differ from measured container duration by more than 3 seconds. Measured media duration governs chunk boundaries; retain both values.

## Labels and artists

- 93 recordings have exactly one supplied raag UUID; 15 have none; 0 have multiple supplied raags.
- 61 distinct supplied raag names/UUID identities. These are corpus annotations, not independently verified interval labels.
- 40 raags have just one labelled recording. 42 have only one proposed principal artist. Detailed counts: `inventory/raag_coverage.csv`.
- 46 recordings lack a true lead flag. Do not silently equate this with absent performer metadata.
- Artist candidate rules/counts: {'explicit_lead': 62, 'sole_credited_voice_review_required': 38, 'album_artist_review_required': 8}. Candidate identities total 11; details in `inventory/artist_candidates.csv`.
- Explicit lead metadata is preserved. A sole credited Voice artist or album artist is a *reviewable grouping proposal*, not a repaired lead flag. All credited artist MBIDs remain available.
- Strictly grouping any shared credited artist, including accompanists, yields 7 connected recording groups with sizes [75, 14, 10, 5, 2, 1, 1]. Primary-vocalist-disjoint evaluation and all-credited-artist-disjoint evaluation must be named separately.
- Keep all 15 unlabelled recordings in the registry. They may contain speech or mixed material: titles are review hints, not a basis for automatic musical labels or automatic exclusion.
- Raag aliases such as `Bhairabi`, `Lalat`, and `Miya malhar` stay as supplied in the inventory. UUID-backed display aliases can be curated later; do not conflate Bhairav and Bhairavi.
- Local metadata does not state redistribution permission: recording licences remain null, pending dataset-level source/licence verification.

## Annotations

| Sidecar | Recordings with file |
|---|---:|
| `bpm-manual.txt` | 67 |
| `ctonic.txt` | 108 |
| `mphrases-manual.txt` | 53 |
| `pitch.txt` | 108 |
| `sama-manual.txt` | 75 |
| `sections-manual-p.txt` | 75 |
| `tempo-manual.txt` | 75 |


All 108 tonic sidecars parsed as finite positive scalar Hz; observed range 130.813–234.432 Hz. Pitch/phrase/section files were inventoried and formats spot-checked, not fully validated for timing or musicological correctness. Section fields appear to use start, index, duration, label; establish a tested parser before use. Supplied tonic/pitch annotations are diagnostics or explicitly named research ablations; raw-audio inference must not depend on their availability.

## Duplicates and leakage

No repeated recording MBIDs, identical audio-file hashes, or identical canonical decoded-PCM hashes were found. No near-duplicate candidates passed the configured Chromaprint screen. **This is not a certificate of no duplicates:** the heuristic only compares similar-duration recordings and small offsets, and can miss excerpts, long offsets, or time-stretched versions. New external material must be checked against the registry before splitting or evaluation.

Every recording is currently `split=unassigned` and `data_role=unassigned`. No training/validation/test assignment has been manufactured, and no leakage-safe split is yet certified. There are no orphan JSON recording directories.

## Storage estimate and chunk policy proposal

For 30-second windows, stride 15, first start **0**, retaining the first window reaching EOF: approximately 10,398 windows across the entire corpus, before silence/reliability decisions. This deliberately differs from the old CNN's negative initial window: MERT expects valid-prefix/right-padding masks. Exact indexing will use decoded sample counts, not rounded container duration.

At two selected layers and float16, nominal token storage is 31.94 GB; one-second trajectories 1.28 GB; float32 summaries 0.17 GB. These are uncompressed upper estimates for full windows, excluding melody, indexes and metadata. Never cache all 24 layers by default. Full extraction has not run.

## Reproduce

From repository root:

```bash
.venv/bin/python3 AI_system/audit_misc_tmp_scripts/audit_saraga.py
.venv/bin/python3 AI_system/audit_misc_tmp_scripts/write_inventory_report.py
```

Configuration: `AI_system/configs/audit.json`. Detailed JSONL, CSV, Parquet, fingerprint arrays, review queue, and completion hash: `AI_system/artifacts/audit/saraga_v1/`. These are local ignored outputs; the small architectural coverage reports are tracked. A rerun regenerates the audit outputs; archive a completed inventory under a new version before using it in an experiment.
