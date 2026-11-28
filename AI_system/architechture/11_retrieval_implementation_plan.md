# Immediate implementation plan: frozen features and exact retrieval

Planning only, 28 November 2026. No production edits, extraction, fitting or evaluation performed for this plan. This follows the implemented first stage and the proposed mathematics in `play_tmp/tmp.tex`.

## Outcome

A query interval should return trustworthy training-reference passages, their original annotations, source identities, relative timestamps and similarity scores. A recording gets a descriptive ranking and interval-level evidence. We then evaluate whether features retrieve raag-related passages across performances instead of mainly matching voice or recording quality.

This is a retrieval baseline. It does not yet detect named musical features, calibrate probabilities, identify unknown raags, detect natural transitions, or implement active learning. The new system will remain useful without an LLM.

## Fixed boundaries

- Reuse `data/AI_sys`, the frozen `stage1_v1` manifests, existing audio stream, MERT adapter and feature cache.
- Do not change stage labels, grouping rules, OOD identities or frozen preprocessing for this baseline.
- Create separate primary and exploratory-combined indexes. Eligibility comes from the matching `*_fit_eligible` flag and completed stage identity, never a folder name or generic source-level eligibility field.
- Reference memory contains training episodes only. Encoding held-out queries is permissible; putting them into an index, choosing settings from test results or fitting transforms on them is not.
- Preserve all original source, parent, duplicate, split, artist and feature provenance. Source annotations remain source annotations.
- Implement first, test on synthetic fixtures and small real samples, then launch bulk extraction as a separate explicitly authorised run. This planning request does not authorise that run.

## 1. Stabilise extraction before expensive work

### Scope

`features/cache.py` currently fingerprints every Python file below `src/ragsense`. Adding an unrelated retrieval module would therefore change the feature namespace. Before bulk extraction, scope the feature-code identity to actual extraction dependencies: audio stream, encoder adapter, cache implementation and shared utilities, plus the existing pinned model/config/decoder/package/device identities. Record broader run/code provenance separately. An extraction-affecting change must still create a new namespace.

The existing smoke entries may remain in their old namespaces. Do not silently reinterpret them as the new protocol. No full cache has been populated, so this is the right time to make that small correction. Leave frozen stage/audio/common files untouched where possible; changing their scientific behaviour requires a new stage version.

Add a durable extraction inventory rather than relying only on overwritten `last_cache_run.json`. Record per run:

- stage and chunk-index hashes; selected experiment/split and expected chunk identities;
- protocol ID and source/code/environment record;
- each `(inventory_id, chronological_index, chunk_id)` mapped to its content key;
- complete/insufficient-audio/missing status, feature path/checksum and real duration;
- cache hits, newly computed entries, failures, elapsed time, bytes and completion state.

Do not assume `chunk_id` alone uniquely identifies an asset: identical audio can legitimately reuse a content key while retaining distinct provenance rows. Shared features do not permit shared experiment eligibility.

### Preflight and extraction scope

Verify stage/config/checkpoint/cache identities, input links, quota, free reserve and expected counts before loading the encoder. Estimate storage from configured dimensions; then measure actual disk size and throughput on a small representative sample. Do not promise runtime from a single warm forward pass.

The current union of primary/combined training and validation is **9,382 chunks**, approximately **28.1 GiB** of nominal uncompressed array data. Compression and metadata change actual storage. This is a planning estimate, not an allocation or measured completed cache.

Initially extract training and validation only. Run the existing per-experiment/per-split interface; overlapping selections should reuse the same content-addressed features. Do not change scientific preprocessing to save space or silently lower precision on OOM. Keep final test and final OOD queries sealed until validation choices are frozen. OOD validation extraction can be a later diagnostic; it is not required to establish this closed-set retrieval baseline.

One GPU process, existing batch-one frozen MERT, bounded CPU decoding. No fine-tuning, intermediate WAVs or waveform augmentation. Retain the existing token/trajectory arrays, masks, summaries and failures. Complete coverage means every requested entry has a valid terminal status, not that every entry necessarily yielded a feature.

## 2. Build a verified feature catalogue

Add a small reader connecting completed stage chunks to one explicitly pinned feature protocol. Do not guess the newest feature directory or combine namespaces.

It must:

- verify stage completion, manifest hashes, cache protocol, status and payload checksum;
- validate finite summary dimensions and norm, deriving dimension from encoder settings;
- expose the float32 summary, valid duration and immutable metadata;
- preserve insufficient-audio entries as failed query/reference coverage, not zero vectors;
- refuse mixed revisions, missing payloads, corruption or unexplained incomplete coverage;
- read summaries without retaining large token arrays in memory.

No PCA, feature standardisation or learned projection is needed. Approximate search, FAISS and a new database dependency are unnecessary for this baseline.

## 3. Build two immutable exact-search indexes

For each experiment, take successfully cached chunks whose recording is explicitly fit-eligible and in its training split. Independently assert no protected/OOD/validation/test recording or parent/duplicate component has entered the reference set.

Write atomically:

- `summaries.npy`: ordered float32 unit vectors;
- `references.jsonl`: matching row order, label ID/name, asset/parent IDs, evidence-duplicate group, broad split group, timing, artists/provenance, audio view path and source/feature checksums;
- `manifest.json`: experiment, stage/feature identities, array/metadata hashes, counts, configuration snapshot and completion information.

On load, verify the experiment, hashes, row counts, metadata alignment and vector properties. An empty usable reference set is an actionable error. Published indexes are immutable; new data/settings produce a new index version.

### Important distinction: split group versus evidence group

Current primary training has **60 recordings but one broad split group**, because shared accompanists connect many performances. Collapsing that split group to one neighbour would make top-3/top-5 retrieval impossible.

Use broad `split_group` to enforce experiment separation. Use original `leakage_group` (duplicate-linked parent groups) plus parent IDs to avoid repeated evidence from overlapping clips or alternate uploads. Do not equate either grouping with proven statistical independence. Distinct parent performances can still share a vocalist; report artist diversity separately.

## 4. Implement exact query scoring and references

Given a valid unit query `z`, calculate `s = Z @ z` over permitted rows using NumPy float32. Re-normalise only for minor numerical norm drift within a declared tolerance; reject zero, nonfinite or incompatible vectors. Batch queries to bound the query-by-reference score matrix instead of constructing a full corpus all-pairs matrix.

Required exclusions are matching source checksum, query parent identity and query duplicate/evidence component when known. Primary evaluation must additionally verify its declared artist/split separation. Broad split groups should not be blindly collapsed as neighbour votes. If a training-recording query loses all candidates under an explicitly requested exclusion policy, return no references with the reason rather than reintroducing excluded items.

Rank passages with deterministic tie-breaking. Initially compare `k in {1, 3, 5}` using validation only. Allow at most one voting reference per duplicate-linked parent group, using its best passage similarity; report the actual available neighbour count. Do not duplicate neighbours to fill k.

For candidate raag r, the first class-support baseline is the fraction of those selected groups labelled r. Break equal support deterministically using supporting similarity and then stable concept ID. Report cosine and vote support as comparative scores, never calibrated probabilities. Independently known similarities shared across concepts do not justify named raag features.

### Query interface

Provide a reusable function accepting cached query summaries/metadata and an index; evaluation reuses this directly. A thin CLI should also accept a local raw audio file, reuse the same continuous decoder/windowing/MERT adapter, and return timestamped retrieval evidence without needing a supplied raag or tonic. Unknown identity on an ad-hoc upload must be explicit; it does not establish independent-test status. Registered source IDs/hashes allow self-exclusion, while new evaluation data still needs registry/subclip auditing.

Each returned reference includes the exact input interval, reference asset-relative interval, original audio path, concept/source annotation, artist if available, similarity, exclusion policy and model/index versions. HF absolute video offsets remain unknown; chunk index must not be converted into invented full-song timestamps. No UI, audio transcription, download service or LLM is required here.

## 5. Recording-level ranking and evaluation

Preserve per-window results. Start with the real-duration-weighted mean of successful-window class-support vectors for a descriptive recording ranking. Report usable/failed coverage and zero-usable outcomes. Padding receives no weight; overlapping windows remain correlated. A coverage-corrected alternative can be compared on validation later, but is not required for the initial vertical slice.

For HF excerpts, additionally aggregate/report by parent-video and duplicate-linked evidence group. Excerpts lack reliable absolute offsets, so no full-song chronology or unique-duration claim follows from averaging them. Bootstrap/resample source-performance/evidence groups rather than treating clips/windows as independent. Report asset-level diagnostics separately from performance/group-level results.

Report at least:

- eligible/query/usable/failed counts and independent support limitations;
- known-query top-1 label accuracy, macro-F1, balanced accuracy and top-3 label recall with explicit class support;
- retrieval label Recall@k and reciprocal rank of the first relevant distinct evidence group, clearly defined as relevance by source annotation;
- per-raag confusion, retrieved-artist diversity where identities exist, source-domain slices and no-candidate cases;
- uniform-random and training-prior/majority baselines at the same query unit;
- recording/group bootstrap uncertainty where there is adequate support; otherwise mark unavailable rather than produce misleading intervals;
- extraction/index/query time and memory/storage measurements.

Known-label metrics use only rows whose `*_evaluation_scope == known`. Keep incidental unseen classes, declared OOD and insufficient-audio outcomes separate. No unknown rejection accuracy is claimed before a calibrated rejection engine exists.

The strict primary test has only **one known-concept recording**; do not present that as broad generalisation. Combined validation has **256 known assets and three incidental unseen assets**, but is exploratory because HF artists are unknown. Report both policies independently without blending them into one score. Artist-disjoint cross-validation and new independent examples are future work, not an unannounced split change.

## 6. Proposed files and commands

Implement only the needed small modules, reusing `common.py`, `audio/stream.py`, `encoders/mert.py` and the existing cache:

| File | Responsibility |
|---|---|
| `configs/retrieval.json` | Paths, experiment/index version, pinned feature protocol, k candidates, tolerances, query batch limit, seed and evaluation units |
| `features/cache.py` | Scoped extraction provenance and durable coverage/run records |
| `features/catalog.py` | Verified cache-to-stage summary reader |
| `retrieval/index.py` | Atomic training-only matrix/index build and loading |
| `retrieval/query.py` | Exact search, exclusions, group-limited evidence, raw/cached query entry points |
| `evaluation/retrieval.py` | Validation/test metrics, grouping, baselines and reports |
| `tests/test_retrieval.py` | Synthetic scientific and integration checks |

Keep the new configuration separate from frozen pipeline/encoder config, so k or output paths do not invalidate waveform features or stage splits. Do not add unused future model knobs.

Proposed entry points (not implemented yet):

```bash
python3 -m ragsense.retrieval.index --experiment primary
python3 -m ragsense.evaluation.retrieval --experiment primary --split validation
python3 -m ragsense.retrieval.query --index <manifest> --audio <local-file>
```

Existing extraction entry points remain valid after the scoped-protocol change. Exact final CLI options should follow the smallest consistent interface during implementation. Configuration and manifests, not these illustrative command strings, are the source of scientific settings.

Research outputs belong in ignored `AI_system/artifacts/retrieval/<version>/<experiment>/`; architectural results under `architechture/`; finalised implementation/run instructions under `docs/retrieval.md`. Record decisions and actual results in root `agent_log.md`.

## 7. Acceptance checks before a bulk run

Synthetic tests must verify:

1. Scoping the feature fingerprint ignores added unrelated retrieval code but changes for extraction/model/preprocessing changes.
2. Incomplete extraction resumes; every selected asset/window keeps its provenance even when it reuses a content key. Corrupt and mixed-protocol caches are refused.
3. No protected split, OOD concept, non-fit-eligible row, parent or duplicate match enters a training index.
4. Exact cosine ranking agrees with hand-computable vectors; deterministic ties and no-candidate/empty/invalid cases are handled.
5. Overlapping same-parent references and alternate-upload duplicates cannot supply repeated votes. Shared-accompanist split components do not collapse all 60 primary recordings into one neighbour.
6. Index row-order/checksum mismatches fail; a loaded index reproduces prior query outputs.
7. Duration-weighted ranking ignores failed/padded samples appropriately; all-failed queries produce no ranking.
8. Known/unseen/OOD query accounting is explicit; performance/group resampling does not count overlapping windows as independent observations.
9. Raw-audio and cached-feature entry points return consistent retrieval from the same fixture preprocessing. No ground-truth query label or annotation tonic enters prediction.

Then run a bounded end-to-end smoke: several legally generated query/reference waveforms plus a few real training/validation windows, build a tiny index, query it, reload it and resume the cache. A small smoke demonstrates mechanics, not raag accuracy. Validate provenance/coverage before the authorised full run.

## Execution milestones

**A — Implement:** protocol fix, extraction catalogue, exact index/query and evaluator with synthetic tests. No bulk work.

**B — Verify:** bounded real-audio smoke, resume/reload tests, disk/throughput measurements and complete input/reference/query lineage.

**C — Authorised bulk development run:** extract the train/validation union once, build the two indexes, compare the predeclared k choices on validation, report limitations and freeze the baseline settings.

**D — Authorised final evaluation:** only after freezing decisions, extract/query protected known and final-test material and report it once. Preserve all failures and do not tune on that report.

After this block, build the reliable melody/tonic and explicit musical-feature/phrase evidence branch. Temporal models, unknown calibration, local LLM and active learning remain subsequent work. A strong retrieval result does not establish the feature-level musical explanations requested for Bollywood songs.
