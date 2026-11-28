# Implementation blocks and acceptance plan

This plan orders the future build so each musical capability has a testable contract. The present user request authorises design, documentation and Git publication. It does not launch the training jobs described here. The historical V2 build authorisation is not reused to start an unspecified V3 experiment.

## Block sequence

| Block | Deliverables and proposed location | Acceptance gate |
|---|---|---|
| B0 design freeze | This architecture, schemas, parameter/source pins, initial risk register | Diagrams render, local links resolve, JSON/example consistency; human can inspect the design |
| B1 registry and data plan | `src/meikural_v3/data/`, `configs/experiments/`, registry and role overlays | Group leakage checks; protected inheritance across encodes; split/support feasibility; rights/metadata nulls preserved |
| B2 perception pilot | `src/meikural_v3/audio/`, `perception/`, reviewed pilot references | Raw timing/mask fixtures; actual encoder shape/count; independent F0/Sa errors; null/quality behaviour; pinned code and checkpoints |
| B3 frozen baselines | `models/`, `training/`, baseline experiment configs | Reproduce permitted V2 comparison and train linear/melody controls; fit-only transforms and complete coverage |
| B4 hierarchy and structure | Phrase/performance models, annotation importer, `ontology/` | Verified task masks, temporal labels, sequence/section/role evaluation; ablations and no unsupported task outputs |
| B5 open-world evidence | `decision/`, `memory/`, fit-only cross-fit episodes | Unknown/style-shift separation; full-roster ranking; parent-level retrieval/protection; no fake novelty from poor audio |
| B6 LLM coordination | `reasoning/`, `knowledge/`, prompt/tool schemas | Actual local LLM tools; groundedness and adversarial fixtures; timeout fallback; no writes or acceptance overrides |
| B7 release and Studio | `service/`, `ui/`, artifact bundler | Fixed-policy calibration/audit; end-to-end upload→timeline→evidence→export; loopback/privacy; visual browser QA if available |
| B8 reviewed learning | `learning/`, discovery review UI, release transactions | Actual eligible synthetic learning fit, real-data pilot when authorised; regression/recalibration, rollback, withdrawal and drift reindexing |
| B9 independent research report | `docs/`, frozen report/artifact IDs | Known/unknown/structure/learning/LLM metrics with scope/support/failures; no unearned generalisation claims |

Cross-cutting tests live in `tests/`; rerunnable integrity/reconciliation utilities live in `scripts/`. Generated artifacts remain ignored. Do not add empty future package skeletons just to resemble this plan. Implement only the block being tested, while retaining interface contracts for downstream callers.

## Detailed milestones

### B1 registry

Read the existing canonical manifest and corrected combined catalogue, preserving original source splits and role overlays. Create source/protection/artist component IDs and task permission records. Inventory every raag, task annotation, artist and licence before choosing a supported-class roster. New-source access is a separately auditable acquisition task. No source copy, silent alias or automatic role repair.

Tests include parent clips crossing roles, principal/expanded-credit overlap, protected re-encode/short excerpt, unresolved artist scope, original-test counterpart propagation, missing metadata and incomplete role assignment. A feasibility failure produces a support report rather than a random chunk split. First independent review selection comes only from eligible development parents.

### B2 pilot before bulk processing

Run bounded permitted passages covering voice, instrumental lead, low quality and sparse/failed tonic cases. Check source checksum, continuous resampling, exact sample masks, encoder timebase, padding and overlap stitching. Validate F0/Sa on independent reviewed references. Inspect a few exported contours and playback them. Record RMVPE admission status rather than fetching an arbitrary fork checkpoint. Bulk cache extraction waits for the approved protocol and explicit run scope.

### B3–B5 musical capability

Freeze the experiment role snapshot and predeclared controls. Fit custom heads before adapters. Require aggregate labels to supervise aggregate examples; use masked independent phrase/structure annotations for local tasks. Prototype the sequence model at one seed before spending three-seed/cross-fit compute. Full fitting runs require complete eligible feature coverage; no silent omission of failures.

Audit errors by source, known artist, duration, voice/instrument, pitch/Sa quality and confusable concepts on development material. Compare new representations against existing baselines and mandatory ablations. Protect internal unknown episode identities against fit, theory leakage and replay. Save all negative controls; no result is erased because the design expectation was wrong.

### B6 actual LLM loop

Serve the pinned model in an isolated environment. Start with evidence-summary, interval inspection, candidate comparison and reviewed-theory lookup; add only tools needed by evaluated interactions. Enforce opaque IDs, role filters and tool budgets before execution. Test fabricated citations, prompt injection in metadata/theory, out-of-bounds requests, conflicting measurements, protected-memory requests, attempted training/activation and service failure. Verify actual model outputs as well as mocked tool mechanics.

### B7 Studio and release

Build on the existing upload/playback/timeline interaction. Keep the LLM interaction beside the musical evidence. Mark automated section/role estimates and unavailable tasks. Enable unknown-group views only for eligible opt-in observations. Calibrate/audit the full frozen policy and publish a research release even if supported identity must remain unavailable. Run HTTP checks plus real browser upload, seeking, keyboard/focus, review form, error and cancellation checks when a browser host is available. Never describe HTTP-only checks as visual QA.

### B8 learning

Use isolated fixtures for mechanics first, then an explicitly authorised eligible real-data episode with a separate query set. Test duplicate admission, withholding, contradictory labels, class-map extension, partial training failure, concurrent activation drift, rollback and withdrawal. Record whether new concept gains are measured and how many independent support groups were supplied. Class/prototype updates and language-policy updates have distinct release gates.

## Definition of a complete V3 research build

Raw audio can be analysed through the implemented supported tasks; timelines/evidence are playable; unknown and inadequate evidence remain distinct; the local LLM successfully uses validated tools; opt-in discovery/review and authorised learning are reversible; a fresh permitted environment can reconstruct a versioned experiment; every output cites model/data/protocol identities; metrics and unsupported capabilities are visible. A complete build does not require falsely asserting that every aspirational accuracy target has already been met.

## Existing-system boundaries

Preserve `STFT_trial/`, frozen `AI_system/` scientific utilities and experiments, and `AI_system_v2/` source/results. Reuse utilities in place with pinned provenance where compatible. V3's `run.py`, package, requirements lock and serving implementation are future artifacts, not commands users can run today. Keep root README directed to working V2 while linking this design. No new checkpoint, dataset, upload, feedback DB, environment or credential enters the design commit.
