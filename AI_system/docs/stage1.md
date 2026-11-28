# Stage 1: frozen data, splits, chunks and cache

Implemented 2026-11-23. Central settings: `AI_system/configs/pipeline.json`; encoder settings remain in `AI_system/configs/encoder.json`. Original corpus/view manifests and raw symlink layout were not changed. Stage-specific final labels/splits override directory-name hints for experiments.

## Label and performer policy

Ten explicitly configured spelling aliases are accepted as administrative normalisation, with supplied names, source annotations, confidence=null and original provenance retained. This is not expert verification of musical content. Broad Malhar/Sarang/Yaman and compound raags remain distinct. All 15 unlabelled recordings stay outside supervised fitting.

Saraga principal artist is selected from one explicit lead, otherwise the sole credited voice agreeing with the album artist, otherwise the sole album artist. All 108 have one candidate under this rule. Splitting is stricter: every shared credited Saraga musician MBID, including accompanists, joins a component, along with parent performance and duplicate-candidate components. No performer names were guessed for HF data.

A primary experiment excludes all unknown-artist HF examples. A separate exploratory combined experiment admits eligible HF training/validation data while explicitly disclaiming artist disjointness for those unknown performers. Do not report combined metrics as the primary artist-generalisation benchmark.

## Frozen experiments

Seed 2026. Saraga components are allocated greedily toward 70/15/15 duration targets; class coverage cannot be guaranteed with seven musician-connected components. HF known-label development videos are grouped with duplicate candidates and deterministically allocated toward 15% validation duration; supplied test groups are never used for fitting. All alias/split decisions were made before acoustic model results.

| Asset split | Primary strict Saraga | Exploratory combined |
|---|---:|---:|
| Train | 60 | 1,465 |
| Known-development validation candidate assets | 14 | 259 |
| Saraga held-out test candidate assets | 19 | 19 |
| Supplied known-raag external test | excluded | 138 |
| OOD validation | excluded | 100 |
| OOD final test | excluded | 66 |
| Reserved supplied-test clips of OOD-validation raags | excluded | 6 |
| Unlabelled pool | 15 | 15 |
| Missing-artist exclusions | 1,960 | 0 |

OOD validation raags: **Durga, Deshkar**, using only eligible source-training groups. Their six supplied test clips stay reserved and are never used to calibrate. OOD final-test raags: **Charukeshi, DarbariKanada**, excluded entirely from fitting and calibration; their original source-training clips become held-out data too. These selected withheld identities are fixed in config and reported separately from incidental unseen classes.

Primary has 39 training concepts, but only eight known-concept validation recordings and one known-concept test recording. The remaining held-out Saraga labels are unseen relative to its training concepts. This strict test has insufficient support for a meaningful broad closed-set headline result. Combined has 61 training concepts; validation contains 256 known and three incidental unseen assets; Saraga test has four known and 15 unseen; all 138 known external-test clips have concepts in training. Use explicit `*_evaluation_scope` fields and per-class support counts, not the raw held-out count as a closed-set denominator. Future artist-grouped cross-validation or new independent recordings are needed for stronger generalisation claims.

Protected original test clips remain 150 in total (138 known, six final OOD, six reserved). Zero crossings were independently checked for known Saraga artist IDs, parent recording IDs, file checksums and conservative split components. Unknown HF artists remain a documented limitation, not an inferred disjointness guarantee.

## Outputs and immutability

`AI_system/artifacts/pipeline/stage1_v1/` contains:

- `identity.json`: resolved config, original view/registry hashes and stage/audio/common source hashes.
- `recordings.jsonl`: final labels, principal-artist provenance, split components, experiment-specific split/scope and fitting flags. Original source eligibility fields remain unchanged for provenance; use `primary_fit_eligible` or `combined_fit_eligible` explicitly.
- `audio_counts.jsonl`: exact decoded/resampled sample counts and decoder identity for every asset.
- `chunks.jsonl`: 12,474 indexed windows with recording/parent/split IDs, integer sample bounds, valid intervals, durations, right padding, label identity and evaluation scope.
- `report.json`, `independent_checks.json`, `COMPLETE`: coverage, limitations and integrity/completion records.

Only consume completed snapshots. Config/source changes are refused in an existing frozen stage namespace; choose a new `version` and `output_root` for changed scientific settings. Source bytes are checked against audited hashes. Rerunning unchanged indexing reuses verified sample counts.

## Exact audio/chunk definition

Decode each file continuously through FFmpeg into finite float32 samples. Obtain channel count through JSON ffprobe and use explicit `pan` coefficients 1/C for arithmetic channel mean, then resample continuously to 24,000 Hz. The initial draft exposed FFmpeg's default stereo gain change in a synthetic test; that draft is archived and is not the published index. The final index and extraction share the corrected decoder.

For N real samples, window W=720,000, stride H=360,000: starts are 0,H,2H,...; retain the first window for which start+W>=N and stop. Valid samples V=min(W,N-start); right padding W-V. No negative initial window. Store start/end samples and `[0,V)` as the compact waveform mask; seconds derive from integer samples. Preserve original HF clip index without pretending separated excerpts form a continuous song.

Indexing streams the full audio, with four bounded CPU decoders; no intermediate WAVs. Feature extraction streams one asset and a small overlapping buffer at a time. It sends only real samples to MERT, whose mask contract excludes right padding from its frontend; padded feature slots are added afterward. The encoder retains its peak-attenuation-only policy and rejects near silence. No old CNN RMS normalisation, annotation tonic input or STFT remapping is introduced.

## Cache contract

`features/<protocol_hash>/<key_prefix>/<content_key>/` stores compressed NumPy arrays and `status.json` completion metadata. The protocol pins encoder config/revision/weight SHA, package versions, device/precision, decoder and scoped extraction-dependency source hashes. Content keys additionally include source audio SHA, integer boundaries, real length, sample rate and window size. Labels are not model inputs. Split/recording provenance remains in frozen manifests and extraction run records.

Arrays: summary float32 [4096]; selected tokens float16 [2,750,1024]; one-second trajectory float16 [30,2048]; aligned token/trajectory masks; float32 per-step valid durations; integer valid sample interval. Unused slots are zero, masks false. Frame quantisation is 1/25 s; real sample duration remains authoritative for recording aggregation. Reload into float32 before fitting small models. Overlapping chunk trajectories must be reconciled on the recording timeline before sequence modelling.

Writes use a same-directory temporary NPZ plus atomic rename; status is published last with payload SHA. Missing status means incomplete/recomputable. Existing payload/status corruption fails loudly. Insufficient-audio outcomes are explicit cached failures. Repeated complete entries are verified and reused; an all-hit run skips model loading. Quotas default to 50 GiB per protocol namespace and a 10 GiB free-disk reserve. No automatic eviction or raw-file deletion. Runtime errors and CUDA OOM propagate rather than changing settings.

Single writer per protocol: `.writer.lock` contains the PID. After an abnormal kill, first confirm the writer is gone, then remove only that stale lock before resuming. Never remove a live writer's lock. No automatic encoder updates, raag training, retrieval fitting or active-learning consolidation occurs here.

## Commands (repository root)

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/AI_system/src${PYTHONPATH:+:$PYTHONPATH}"

# Freeze/verify data grouping, splits and exact sample index:
python3 -m ragsense.data.stage1

# Small cache smoke check; repeat to verify cache hits:
python3 -m ragsense.features.cache --experiment primary --split train --limit 2
python3 -m ragsense.features.cache --experiment primary --split train --limit 2

python3 -m pytest -q AI_system/tests
```

Full extraction is a separate user-launched operation, for example `python3 -m ragsense.features.cache --experiment combined --split train --all`. Select validation/test splits separately as needed; caching frozen representations does not grant permission to insert their episodes into a learning/reference index. Neither full extraction nor training was run in this implementation pass.

## Verification

Nineteen focused tests cover sample bounds for 1/15/30/45/70 seconds; arithmetic channel mean and overlap; deterministic grouping and protected-test refusal; atomic cache interruption/resume, mismatch/corruption, failure outcomes, aligned padding masks; and agreement of streamed vs direct synthetic features. Existing encoder/dataset tests also pass. Two real training windows were cached on CUDA and an immediate rerun returned two cache hits; a short HF clip checks padded feature masks. No model accuracy or calibrated unknown-detection claim follows from these checks.

## Retrieval integration update — 28 November 2026

The exact-retrieval block is implemented; see [retrieval.md](retrieval.md). Extraction now uses a scoped code identity and durable runs/receipts. Historical smoke feature namespaces are not migrated. Recorded first-stage test counts above describe that earlier milestone; the current suite has 31 passing tests. Full train/validation extraction remains user-launched.
