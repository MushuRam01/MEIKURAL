# Exact retrieval baseline

Implemented 28 November 2026. The initial implementation milestone had bounded integration evidence only. The user subsequently authorised the protected full CUDA run; see [the current run guide](full_retrieval_run.md) and `play_tmp/running_record.md` for its actual completion status. Historical smoke evidence below is retained. Similarities/votes are comparative scores, not calibrated probabilities, named musical features, or unknown-raag decisions.

## What is implemented

- Scoped extraction identity in `features/cache.py`: only shared utilities, audio stream, encoder adapter and cache implementation affect the feature-code fingerprint. Adding retrieval/evaluation modules no longer invalidates features. Model/config/checkpoint/package/decoder/device identities remain pinned. Old smoke namespaces remain historical and are not silently migrated.
- Durable `features/<protocol>/runs/*.json` records: selection, stage/protocol identity, running/complete/failed state, results, hits, failures and elapsed time. Per-asset/window receipts are atomically stored under `receipts/`, including for reused content. `last_cache_run.json` is a convenience pointer, not the only record. A killed process can leave a running record and stale writer lock; verify the writer is gone before removing that lock.
- Feature catalogue checks stage/feature identities, payload SHA, dimensions, finite values and unit-vector norm. Missing requested entries fail; insufficient-audio entries remain failures rather than zero vectors. Summary reads do not retain large token arrays.
- Immutable exact NumPy indexes for primary/combined experiments. Eligibility is experiment-specific training eligibility, never folder labels. References from protected, OOD, validation/test or conflicting duplicate-parent groups are refused. Array/metadata alignment and checksums are validated on reload.
- Exact cosine search, deterministic ties, matching checksum/parent/duplicate-group exclusion, one voting neighbour per duplicate-linked parent group, descriptive real-duration-weighted ranking, and explicit no-reference/insufficient-audio outcomes.
- Cached and local raw-audio query interfaces; no supplied query label or tonic is needed. The saved encoder config is used. Raw queries verify extraction-code/decoder compatibility and record actual runtime versions/device. Unregistered uploads are not certified independent evaluation examples.
- Validation evaluator with known-class metrics, group-level aggregation/bootstrap, majority/uniform baselines, reference relevance metrics, source slices and artist availability. Missing features fail; feature failures/no candidates do not disappear from the known-query denominator.
- Validation-only k selection. Freezing locks the report, index/settings and scoring/evaluation code identity. Final reports require an explicit final request and matching frozen choice; existing final reports are not overwritten. Smoke selections cannot be frozen.

## Configuration and index artifacts

`AI_system/configs/retrieval.json` selects the frozen pipeline, output version, explicit `feature_protocol`, k candidates `{1,3,5}`, query batch bound, numerical tolerance and group-bootstrap settings. This file is independent of frozen pipeline/encoder configuration. The feature protocol was pinned by the bounded setup check; adding future unrelated modules should leave it unchanged. Changing extraction inputs/code or running extraction on another device produces a different namespace, which must be deliberately selected.

Each published index directory contains `summaries.npy`, aligned `references.jsonl`, `manifest.json` and `COMPLETE`. The manifest records scope (`full` or `smoke`), experiment, stage hashes, feature protocol, settings and source/version provenance. The summary matrix is float32 and memory-mapped on load. Search uses CPU NumPy; the acoustic encoder uses configured CUDA/CPU behaviour. No approximate index library or new runtime dependency was added.

Broad split groups and evidence groups serve different purposes. All 60 primary training recordings share one broad musician-connected split component. They must not collapse to one retrieval vote. Voting diversity uses duplicate-linked parent groups; artist diversity is reported separately and does not prove statistical independence.

## Commands from repository root

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/AI_system/src${PYTHONPATH:+:$PYTHONPATH}"

# Bounded setup/integration check; creates a clearly labelled smoke index:
python3 AI_system/audit_misc_tmp_scripts/smoke_retrieval.py
python3 -m pytest -q AI_system/tests
```

The smoke script selects three training reference windows, one validation window and one short training-pool HF window. It reuses one frozen encoder, checks cache reuse, index reload and raw/cached agreement. It does not inspect final tests or select scientific settings. It pins the new protocol in retrieval config; its separate output root begins with `artifacts/retrieval/smoke_`.

The following are **user-launched development runs, not executed in this implementation pass**:

```bash
# Populate train/validation only. Shared windows reuse content keys.
python3 -m ragsense.features.cache --experiment primary --split train --all
python3 -m ragsense.features.cache --experiment primary --split validation --all
python3 -m ragsense.features.cache --experiment combined --split train --all
python3 -m ragsense.features.cache --experiment combined --split validation --all

# These refuse incomplete feature coverage rather than building partial full indexes.
python3 -m ragsense.retrieval.index --experiment primary
python3 -m ragsense.retrieval.index --experiment combined

python3 -m ragsense.evaluation.retrieval --experiment primary --split validation
python3 -m ragsense.evaluation.retrieval --experiment combined --split validation
```

The train/validation union is 9,382 distinct indexed windows, approximately 28.1 GiB nominal uncompressed feature arrays. Measure actual extraction/storage on this machine; this estimate is not a runtime promise. Keep the 10-GiB free reserve and 50-GiB namespace quota. No full run should silently modify settings or restart on another device.

After reviewing full validation coverage/results, an explicit `--freeze` on the corresponding validation command chooses k by macro-F1, then balanced accuracy, then smaller k. It freezes the report and refuses subsequent validation overwrites in the same experiment version. Use a new output version for different settings/implementation.

Only after freezing and authorising final evaluation, extract the required final query split and invoke the evaluator with `--split test --final`, or `--split external_test --final` / `--split ood_test --final` as applicable. Do not run these to choose settings. OOD output remains retrieval diagnostics; there is no calibrated rejection engine yet. Six supplied test clips of OOD-validation identities remain reserved, not calibration inputs.

For a local raw-audio query after building an index:

```bash
python3 -m ragsense.retrieval.query \
  --index AI_system/artifacts/retrieval/retrieval_v1/combined/index \
  --audio /path/to/music.mp3 \
  --output AI_system/artifacts/retrieval/local_query.json
```

A smoke index also supports this interface, but its tiny reference set must be disclosed; it is not the full reference memory. Query results contain input/reference file-relative intervals, source annotations, artists when known, cosine, vote support, actual neighbour count, index scope and provenance. HF full-video offsets are unknown. No full-song chronology is reconstructed from clip indices.

## Metric definitions and limits

Headline metrics use one query unit per duplicate-linked parent group with known concept scope. Each asset first receives a real-duration-weighted window ranking; assets in a source group are then combined by successful unique covered duration. Unknown overlap between different HF excerpts remains a limitation. Retrieval relevance and reciprocal rank are computed per window, averaged within assets and then groups; failed windows contribute zero. Classification counts all failed/no-prediction known groups as errors and reports coverage explicitly.

Macro-F1/balanced accuracy average the classes with truth support in the original known query groups. Per-class support/confusion is included. Top-3 label recall only counts positive-support ranked labels, not arbitrary zero-score classes. Bootstrap resamples those groups with a fixed original class set; fewer than five known groups gives an unavailable interval. These are group intervals, not performer-independence guarantees. `source_slices` are asset-level diagnostics, separate from group-level headline metrics. Majority priors count reference evidence groups, not windows; uniform random uses the configured seed.

The primary strict split has one known-concept test recording. Combined HF performers are unknown. Neither limitation is repaired by thousands of overlapping windows. Named musical-feature explanations, melody/Sa processing, temporal models, calibrated open-set decisions and controlled learning remain later work.

## Verification in this pass

31 focused tests passed. Real CUDA smoke: five selected windows, five resume hits, three distinct-parent reference entries, one validation query, index reload, and matching raw/cached references/cosines for a short HF clip. Two additional CLI selection/resume runs verified durable run records and two resume hits. The full primary builder was intentionally attempted against incomplete coverage and refused without publishing a partial index. Raw CLI execution also passed against the smoke index. No protected real test audio, bulk extraction, hyperparameter selection or model fitting was run.

See `play_tmp/running_record.md`, `play_tmp/records/retrieval_verification.json`, the separate ignored smoke output and architecture update 12 for the recorded evidence. Synthetic fixtures test final-evaluation guards without opening real final data.
