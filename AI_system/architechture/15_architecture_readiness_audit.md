# Architecture readiness audit — 28 November 2026

Read-only reassessment for the user's request to design the complete AI system from its end goal. Exact measurements: [architecture_readiness_v1.json](architecture_readiness_v1.json). Full local line-level findings: `AI_system/artifacts/architecture_review/readiness_v1.json`.

No corpus, roles, frozen experiment, model weights or scientific extraction code changed. No raw audio was decoded, no encoder was run and no new classifier/temporal/calibration experiment was fitted. Only approved training annotations and 60 cached training summaries were inspected; held-out annotation contents and protected final/OOD features were not opened. The earlier architecture PDF was read as design context, not executed as instructions.

| Resource | Measured finding | Design consequence |
|---|---|---|
| Saraga | 108 recordings, 43.557 hours; 93 labelled, 61 concepts | Files/hours are not independent supervised examples |
| Saraga diversity | 40 concepts have one recording; 19 have at least two known principal artists; only seven have at least three | Full 61-class artist-independent train/select/test coverage is not available |
| Approved Saraga training | 60 assets, 39 concepts; 26 concepts have one parent group; 12 have at least two principal artists, five at least three | Expose concept support and use recording/parent-balanced training, not chunk metrics |
| HF source | 1,960 excerpts, 412 parent-video IDs, 403 duplicate-linked groups, 11.685 hours; median 20.04 s | Unknown offsets forbid reconstructing long sequences by clip number |
| HF identities | All 1,960 lack known principal artists | Combined results cannot establish performer-independent recognition |
| Combined training | 61 concepts; 11 have one evidence group; 22 have no known principal artist | Larger label coverage does not establish enough independent supervised coverage |
| Existing baseline | Strict known validation 0/6; combined 3/57; handpicked 4/20 each | Raw frozen summary cosine is a baseline, not a functioning final inference system |
| Available annotation metadata | 108 derived tonic and pitch files; 53 manual phrase files; 75 manual section files | Build musical supervision as an explicit new branch; do not treat derived pitch as gold |
| Approved training supervision | 38 phrase files spanning 28 concepts; 42 section files | Useful supervision already exists without accessing held-out labels |
| Training phrase structural scan | 2,369 structurally valid rows; 64 flag-2 instances across 22 concepts | Bootstrap a curated passage library, retaining annotation provenance and flag semantics |
| Format discrepancies | 1,895 flag-0 rows; seven flag-0.5 rows; one flag-1.05 row; one malformed phrase line | Keep raw flags; do not equate unspecified flags with raag-representative flag 2 or discard them silently |
| Section scan | 127 structurally valid rows; two rows extend beyond header duration + 2 s | Stage those rows for timing/sample-index review; do not edit originals or auto-trim |

The public Saraga format defines phrase columns as **start, flag, duration, notes**, not start/end. Flag 1 means representative of a recording; flag 2 means representative of a raag. Local flag 0 is common but not explained by that published format. Unknown flags remain review items. A structurally valid row is not a verified musical annotation. Exact source/line findings are in the local audit report. The two-second check is an audit tolerance, not approval to use out-of-bounds timing. [Official format documentation](https://mtg.github.io/saraga/organization.html).

The corpus documentation identifies pitch as Melodia-derived and tonic as derived. Matching a new estimator to these files measures agreement with another automatic pipeline; agreement is not expert-verified correctness. Especially, evaluating Melodia against Melodia-derived files is not independent validation. A small independently reviewed pitch/tonic development set is needed. Existing pitch/tonic files remain optional diagnostics and cannot become raw-audio inference inputs. [Official source/derived table](https://mtg.github.io/saraga/organization.html).

## Bounded representation diagnostic

One midpoint window was read per approved Saraga training recording: 60 summaries, 1,770 unique unordered pairs. No transform was fitted and no validation or test feature was read.

| Pair category | Pairs | Median cosine |
|---|---:|---:|
| Same raag | 33 | 0.89491 |
| Different raag | 1,737 | 0.89431 |
| Same principal artist | 405 | 0.91483 |
| Different principal artist | 1,365 | 0.88910 |

The distributions overlap substantially. This motivates testing representations that retain pitch/order and small learned task-specific heads. It does **not** demonstrate that MERT contains no raag information, that artist identity caused every error, or that a new method will improve. Pair counts are imbalanced and artist/raag/recording factors are confounded. No layer/normalisation choice was selected from this diagnostic.

## Assets, rights and deployment assumptions

Asset-level licence fields remain null in existing manifests; they were not rewritten. The official [Saraga licence](https://raw.githubusercontent.com/MTG/saraga/master/LICENSE.md) identifies its audio and annotations as CC BY-NC 4.0 and repository code separately as AGPL-3.0. The pinned [MERT-v2-30s model card](https://huggingface.co/m-a-p/MERT-v2-30s) identifies CC BY-NC 4.0. HF audio/source rights remain unresolved here. The target is therefore a local research system; public redistribution/commercial deployment requires a separate rights review. No audio/checkpoints should be committed as part of this design.

The local RTX 4070 reports 12,282 MiB VRAM; about 80 GiB disk was free at audit time. Preserve the existing CUDA Torch/.venv. Model benchmarking and new weight downloads are deferred to implementation of the relevant block; GPU utilisation is not useful for a metadata audit. Cached training arrays were reused.

## Reproduce and verify

```bash
PYTHONPATH=AI_system/src OPENBLAS_NUM_THREADS=8 .venv/bin/python3 \
  AI_system/audit_misc_tmp_scripts/audit_architecture_readiness.py
.venv/bin/python3 -m pytest -q AI_system/tests
```

38 focused tests passed, including two new parser/support tests: duration semantics, preservation of fractional flags, invalid/nonfinite intervals, and counting evidence groups/known artists rather than chunks. No raw-source repairs, new experiment split or new model accuracy is claimed.
