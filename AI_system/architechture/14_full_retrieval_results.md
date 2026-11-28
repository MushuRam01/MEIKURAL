# Full frozen-feature retrieval run — 28 November 2026

**Completed on RTX 4070 using root `.venv`.** Pinned pip installation and `pip check` passed; CUDA Torch 2.9.0+cu126 was preserved. No gradient training occurred: MERT stayed frozen and training-only reference memory was fitted.

## Data and correction

The initial full extraction cached 9,362 development windows in 802.19 seconds, zero failures. A strict validation guard then exposed two Saraga validation recordings whose expanded credits were empty but whose explicit principal artist was present in training. No validation choice or external model output had been produced. The failed first run and original stage remain historical.

The reference join now uses the union of principal-artist and expanded-credits MBIDs. The new `handpicked_v2` overlay quarantines those two validation groups, plus the six previously quarantined fingerprint-related source groups. It preserves all 60 eligible primary training recordings and all 1,450 eligible combined training assets. The corrected development selection has **9,138 windows**; all were cache hits, verified in 18.91 seconds, zero failures. The removed 224 validation windows remain cached historical artifacts and never enter either reference index. A metadata check found no remaining principal/credited Saraga artist spanning retained roles; this is not proof against every uncredited performer or duplicate.

The read-only external audit covered 20 performances/7 user-labelled folders, 26 source/external fingerprint candidate pairs, six implicated source groups, and no detected within-external candidates. Both policies retain all seven external concepts. Tiled fingerprinting is heuristic, not a certificate of independence. Artist identities from filenames remain unverified. The eight excluded groups and correction provenance are frozen in `AI_system/artifacts/handpicked/handpicked_v2/protection.json`; original stage1_v1 and source audio are unchanged.

## Measured results

| Experiment | Training references | Candidate raags | Frozen k | Known internal groups | Internal top-1 | Handpicked top-1 | Handpicked top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 6,185 | 39 | 1 | 6 | 0.0% | 20.0% (4/20) | 35.0% |
| combined | 7,650 | 61 | 5 | 57 | 5.3% | 20.0% (4/20) | 25.0% |

Internal selection used macro-F1, balanced accuracy and smaller k, in that order, over k={1,3,5}. Both choices were frozen before either handpicked prediction. Primary internal macro-F1 was 0; combined was 0.03958. Unseen internal classes are not forced into the closed-set denominator. The strict known-validation denominator is six groups after the artist correction, not eight; its original final known test still has one recording and was not queried.

Handpicked macro-F1: primary 0.23129, combined 0.27891. Balanced accuracy: primary 0.26190, combined 0.23810. All 20 files have predictions; **2,567/2,567 external windows were usable**, with zero failed windows in either experiment. There are 20 external evidence groups under the heuristic audit, not 2,567 independent tests. Both group-bootstrap top-1 intervals are 5–40%; they do not establish performer independence.

These are weak baseline results. Full-song averages of frozen encoder similarity are not sufficient evidence for dependable raag recognition. The experiment does not establish which acoustic factor caused each error. No k, layer, gain rule, label mapping or reference policy was adjusted using these external results. More independent testing and a separate measured musical/temporal or supervised-model experiment are needed; no automatic learning from this set occurred.

## Outputs and verification

- Active configs: `AI_system/configs/{handpicked_v2,retrieval_handpicked_v2}.json`.
- Full indexes and frozen selections: `AI_system/artifacts/retrieval/retrieval_handpicked_v2/{primary,combined}/`.
- External results: `AI_system/artifacts/handpicked/handpicked_v2/{primary,combined}/`: 20 per-performance JSON/PNG pairs each; `song_predictions.csv`, all-class `window_scores.csv`, confusion image, aggregate report and checksummed completion marker.
- Logs: `AI_system/artifacts/runs/retrieval_handpicked_v2/`. Initial full extraction/overlap audit/environment logs remain under `retrieval_handpicked_v1/`; external fingerprint payloads are referenced in place from the initial audit, not duplicated.
- Tracked exact summary: `play_tmp/records/full_retrieval_run.json`.

External GPU encoding plus primary scoring/plots took 191.61 seconds; combined reused the external cache and finished in 23.17 seconds. Initial development GPU peak allocation was 2,704,533,504 bytes (2.52 GiB); sampled nvidia-smi usage was about 2.8 GiB. Four audit workers, eight BLAS/OpenMP threads, a single encoder and a bounded asynchronous compression writer were used. Short-file decoder startup reduces full-run throughput relative to warmed long-file throughput. About 80 GiB free disk remained at completion (the exact environment record is authoritative).

36 focused tests passed, including principal-artist fallback with leakage rejection. Ruff, shell syntax, pip dependency and Git whitespace checks passed. The full-run verification script independently reloaded/checksummed both indexes and frozen choices, reconciled all file/window counts and recomputed per-file metrics, checked training-only/exclusion eligibility, and verified all 40 performance plots plus both confusion/score outputs. A real performance plot and confusion plot were visually checked. No published index is partial.

Scores are comparative neighbour support, not probabilities. All 39/61 candidate raags were searched; adding the true label to plot display did not restrict prediction. User-provided whole-performance labels are not verified per-window labels. Handpicked material was already explored in old STFT work and is external development validation, not pristine blind testing. Original protected stage final tests and OOD queries remain sealed. Unknown rejection, named musical-feature explanation, melody extraction, encoder fine-tuning and controlled learning remain unimplemented.

Resume with `bash AI_system/scripts/run_handpicked_retrieval.sh`; it includes pinned pip installation, CUDA assertion and dependency checks. Do not run simultaneous writers. Changed audio/settings require a new audited version. Inspect/reconcile published results without inference using `PYTHONPATH=AI_system/src .venv/bin/python3 AI_system/audit_misc_tmp_scripts/verify_full_retrieval.py`.
