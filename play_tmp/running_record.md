# Running record: MEIKURAL AI-native pipeline

Updated 28 November 2026. The authorised full protected retrieval experiment is now complete; see the final section and records/full_retrieval_run.json. Earlier sections preserve milestone history. This file separates completed implementation/checks from pending full-data experiments. Numerical fixture results are not raag-generalisation results.

## Completed foundation (earlier milestone)

- Source-preserving `data/AI_sys` view: 2,068 audio assets in 520 source-performance folders.
- Versioned label normalisation, conservative grouping and primary/combined splits.
- 12,474 sample-exact windows; original source/test provenance retained.
- Frozen MERT adapter, masks and resumable cache; original first-stage suite had 19 passing tests.

## Completed now: exact retrieval implementation

| Component | Current state |
|---|---|
| Extraction fingerprint | Scoped to actual extraction dependencies; unrelated retrieval modules do not invalidate it |
| Cache run records | Durable per-run state/coverage and per-asset/window receipts; reused features retain distinct provenance |
| Feature catalogue | Explicit pinned protocol; stage/feature checksums, finite dimension/norm checks; missing entries refused |
| Exact index | Training-only float32 matrix plus aligned metadata and immutable completion manifest |
| Retrieval | Exact cosine, deterministic ties, source/parent/duplicate exclusions, one voting neighbour per evidence group |
| Raw-audio query | Existing decoder/MERT reused; no supplied label or tonic; runtime/index provenance returned |
| Recording ranking | Real-duration-weighted descriptive scores with coverage/failure disclosures |
| Validation | Known-group metrics, baselines, support/confusion, group bootstrap and artist/source diagnostics |
| Final-test controls | Require matching frozen validation choice; bind report/index/settings/scoring code; refuse final-report overwrite |

The broad musician-connected split group is not the voting unit: all 60 primary training recordings share one such component. Parent/duplicate evidence groups provide voting diversity while the broad component enforces split separation.

## What actually ran

1. `python3 -m pytest -q AI_system/tests`: **31 passed**. This includes synthetic final-test fixtures, not real final-test queries.
2. Ruff: passed. `pip check`: no broken requirements. Git whitespace check: passed.
3. `python3 AI_system/audit_misc_tmp_scripts/smoke_retrieval.py` on CUDA:
   - five selected real windows cached;
   - immediate resume returned five hits;
   - three training references from three distinct parent groups indexed and reloaded;
   - one known-concept validation window queried;
   - raw versus cached retrieval on one 20-second HF training clip agreed in references and cosine scores.
4. Cache CLI, `--experiment primary --split train --limit 2`, followed by the same command: successful; resume returned **two hits** and two durable CLI run records exist. The active protocol now contains six bounded-proof feature entries.
5. Raw query CLI executed on the short HF training clip against the **smoke index**: passed, without query ground truth or annotation tonic.
6. The default full primary index builder was intentionally attempted with incomplete features: it correctly refused missing coverage and published no partial full index.
7. Frozen stage/data/audio/common source identities were checked unchanged. The selected scoped feature protocol matches current extraction code.
8. Updated HTML/SVG and mathematical walkthrough: five scenario controls, desktop/mobile fit and local-only page resources passed headless Chrome checks. LaTeX compiled without warnings.

## Exact local records

- [Machine-readable verification](records/retrieval_verification.json)
- Active extraction protocol: `b9e0ead2618bde6591cc66e850483da97d7a1f2829b8c9cdfe86ca83dcb8cba4`
- Smoke directory: `AI_system/artifacts/retrieval/smoke_b9e0ead2618b/`
- Smoke index: `primary/smoke_index/` inside that directory. Its manifest explicitly says `scope=smoke`.
- Smoke validation: `primary/smoke_validation.json`; one query, no scientific k selection.
- Raw CLI output: `raw_query_cli.json` in the smoke directory.
- Cache CLI history: `AI_system/artifacts/pipeline/stage1_v1/features/<protocol>/runs/`.
- Bounded execution and intentional missing-coverage logs: `AI_system/artifacts/current_state/retrieval_*.log`.

A tiny profile of the three-reference index was also recorded in the JSON. Its timing and process memory include a very small fixture/import context and must not be extrapolated into a full-corpus throughput or VRAM budget.

## Not run / next execution

No full 9,382-window train/validation extraction, full reference index, scientific validation sweep, validation freeze, real final-test/OOD evaluation, or raag-model training has run.

Next, in an explicitly authorised development run:

1. Extract/cache primary and combined training/validation selections; shared content is reused.
2. Verify complete terminal coverage, including explicit insufficient-audio failures.
3. Build separate full primary and combined indexes.
4. Evaluate the predeclared k values on validation only; inspect support and failures.
5. Freeze the selected baseline and only then run authorised final evaluations.

Exact commands are in [retrieval.md](../AI_system/docs/retrieval.md). The strict primary test has only one known-concept recording; combined HF artists remain unknown. There is no calibrated unknown-rejection engine or named musical-feature detector yet. Those limits cannot be removed by better-looking similarity scores.

## Explanatory artifacts

- [Interactive architecture](index.html)
- [Standalone diagram](architecture.svg)
- [Math walkthrough](tmp.tex) and its refreshed [compiled copy](tmp.pdf)

Examples in the walkthrough remain hypothetical. Real smoke outputs are implementation evidence, not evidence that those scenario claims have been achieved.

## Proposed next run — awaiting review/go-ahead

[Full run plan and command sequence](full_run_plan.md) includes the 20 handpicked external performances as evaluation-only data. Only file listing/header inspection ran for this plan. Duplicate/excerpt protection must happen before bulk extraction/indexing; a small audit/batch adapter and exclusion-overlay support are still needed. No handpicked inference, full extraction, k freeze or original final-test evaluation was launched.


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

External GPU encoding plus primary scoring/plots took 191.61 seconds; combined reused the external cache and finished in 23.17 seconds. Initial development GPU peak allocation was 2,704,533,504 bytes (2.52 GiB); sampled nvidia-smi usage was about 2.8 GiB. Four audit workers, eight BLAS/OpenMP threads, a single encoder and a bounded asynchronous compression writer were used. Short-file decoder startup reduces full-run throughput relative to warmed long-file throughput. About 81 GiB free disk remained at completion (the exact environment record is authoritative).

36 focused tests passed, including principal-artist fallback with leakage rejection. Ruff, shell syntax, pip dependency and Git whitespace checks passed. The full-run verification script independently reloaded/checksummed both indexes and frozen choices, reconciled all file/window counts and recomputed per-file metrics, checked training-only/exclusion eligibility, and verified all 40 performance plots plus both confusion/score outputs. A real performance plot and confusion plot were visually checked. No published index is partial.

Scores are comparative neighbour support, not probabilities. All 39/61 candidate raags were searched; adding the true label to plot display did not restrict prediction. User-provided whole-performance labels are not verified per-window labels. Handpicked material was already explored in old STFT work and is external development validation, not pristine blind testing. Original protected stage final tests and OOD queries remain sealed. Unknown rejection, named musical-feature explanation, melody extraction, encoder fine-tuning and controlled learning remain unimplemented.

Resume with `bash AI_system/scripts/run_handpicked_retrieval.sh`; it includes pinned pip installation, CUDA assertion and dependency checks. Do not run simultaneous writers. Changed audio/settings require a new audited version. Inspect/reconcile published results without inference using `PYTHONPATH=AI_system/src .venv/bin/python3 AI_system/audit_misc_tmp_scripts/verify_full_retrieval.py`.


## 2026-11-28 — End-goal architecture reassessment completed

The user requested ideation of the whole AI system from scratch and authorised needed audits. Completed a read-only readiness audit and proposed the new target architecture; no new training, decoding, encoder inference, calibration or split/role changes occurred. Current proposal: [architecture 16](../AI_system/architechture/16_target_ai_architecture.md); [short system walkthrough](target_ai_system.md); [measured audit](../AI_system/architechture/15_architecture_readiness_audit.md).

- Approved training: 38 manual phrase files, 2,369 structurally valid rows across 28 concepts; 64 flag-2 raag-representative candidates across 22 concepts. Flag 0 (1,895 rows), 0.5 (seven), and 1.05 (one) differ from the public format and remain review items. One malformed phrase line and two out-of-bounds section rows were staged in the audit report, not repaired. Supplied pitch/tonic are derived automatic evidence, not independent gold.
- Source support: 40/61 Saraga concepts have one recording, 19 have at least two known principal artists, seven have at least three. HF's 1,960 excerpts have 412 parent IDs/403 duplicate-linked groups and unknown principal artists. More chunks do not create independent performer coverage.
- Bounded training-only representation check: one midpoint cached summary per 60 Saraga training assets. Median cosine same/different raag 0.89491/0.89431; same/different principal artist 0.91483/0.88910. Confounded, imbalanced descriptive pairs, not causal proof or accuracy. No feature transform or classifier fitted.
- New target retains perception/cache/registry while adding actual small supervised raag learning, measured melody and verified phrase evidence, temporal inference, calibrated abstention, typed evidence and explicit human-controlled consolidation. Optional LLM cannot classify raw audio, invent musical claims or approve updates. All new capability blocks are proposed, not implemented.
- Immediate next implementation: annotation review/import and a small independently reviewed raw-audio pitch/Sa pilot; next a recording-balanced cached-feature classifier control, then phrase/concept/temporal/open-world and feedback gates. Full extraction of new melody features waits for pilot validation and authorisation.
- 38 tests passed in 3.49 seconds, including two new audit helper checks. Ruff and git whitespace checks passed. Scoped extraction hashes and both original frozen k/index/report identities remained intact (k=1 primary, k=5 combined). Existing weights/CUDA build, historical CNN and raw corpus unchanged. No new dependencies or checkpoints installed. Original PDF inspected as context only; new deliverables are Markdown/Mermaid, not a newly rendered PDF or tested UI implementation.


## 2026-11-29 — Implemented end-to-end prototype

Current base release **system_v3** is running at http://127.0.0.1:8765. Start/restart with `.venv/bin/python3 AI_system/run.py serve`; all commands and implementation mathematics are in [the AI guide](../AI_system/README.md) and [methods/limits](../AI_system/docs/system.md). [Architecture17](../AI_system/architechture/17_system_implementation.md) records exact execution; [system_demo.md](system_demo.md) is the presentation walkthrough.

Implemented: CUDA-fitted parent-balanced raag head, separate selection/calibration groups, protected exact references, raw/cached audio inference, experimental melody/Sa and five usable source-phrase contours, overlap-aware duration decoder, cautious decision states, local playback/plots/export, staged feedback, explicit fingerprint/protocol-authorised retraining, replay/regression/recalibration, atomic publication and rollback/withdrawal. The optional LLM is absent; explanations are templates grounded in result data.

Measured leading-candidate external results: strict 6/20 top-1 and 6/20 top-3; combined 4/20 and 6/20. Both have zero failed windows across 2,567 windows each. Strict decisions are unvalidated (too little calibration); combined abstains on all files (19 unmatched, one sparse-class candidate). No accepted whole-file decision or statistically reliable improvement claim. Final fit exactly repeats development ridge weights (maximum difference 0.0) with Python-source/package snapshots and no external-guided tuning. MERT remains frozen; old stage/final/OOD test roles and all old frozen retrieval identities remain intact.

53 tests passed in 4.43 s; Ruff/pip/shell/JavaScript/HTML bindings/whitespace checks passed. Real CUDA raw/cached equality (cosine1.0/maxdiff0), actual CPU inference with runtime disclosure, protected re-encoded-excerpt refusal and final raw-audio HTTP app flow passed. API tests cover authorisation, publication/rejection and withdrawal; synthetic release fixtures are not real musical improvements. Browser host unavailable; no interactive visual verification claimed. The service is loopback research-only, learning off and real feedback count zero.

Exact profile metrics: [records/system_implementation.json](records/system_implementation.json). Verification evidence: [records/system_verification.json](records/system_verification.json). Logs/artifacts live under ignored `AI_system/artifacts/runs/system_v3/` and `AI_system/artifacts/system/system_v3/`; earlier control/smoke evidence stays in v1/v2. No raw files or historical CNN sources were changed.

Unresolved: independent human pitch/Sa/phrase reference, weak known-class support/unknown HF artists, validated musical fusion/temporal grammar, real film/mixture/OOD generalisation and measured label efficiency. The software runs end to end; those capability claims remain gated by evidence.
