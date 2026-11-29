# Implemented V3 reference profile

> Historical context. Use [the profile 003 master guide](master_003.md) for current commands. Old pilot weights/diagnostics were cleaned after preserving their outcome; the optional helper needs an existing compatible release.

This page records the original 001 build. The [002 pipeline guide](pipeline_002.md) and [preparation checks](pipeline_002_summary.json) describe the active corrected implementation. The material contrastive issue below has been fixed in 002; encoder LoRA and the downstream evaluation paths are now implemented, with data/service/validation gates retained.

This is an executable **training-ready research implementation**, not a trained V3 accuracy result. Entry: `.venv/bin/python3 AI_system_v3/run.py`. Runtime: `configs/system.json`. Architecture reference: `configs/design_v0_1.json`. Earlier systems and their frozen scientific artifacts remain unchanged.

The subsequent [readiness audit](readiness_2026-11-29.md) found that the default two-group microbatch makes the contrastive objective identically zero. Correct or explicitly disable that objective in a new profile before the main experiment. The core frozen-encoder path supports a controlled pilot; full intended-pipeline and encoder-fine-tuning readiness are not established.

## Working components

| Area | Implemented | Evidence/remaining gate |
|---|---|---|
| Registry | Corrected 1,802-asset, 61-class import; 332 fit / 28 selection / 29 known-calibration / 21 unknown-calibration groups | Real metadata audit; exploratory HF artist limitation retained |
| Features | Shared frozen MERT frames, raw-audio rhythm, experimental melody/Sa, content/protocol receipts and corruption checks | Bounded real preparation; no new full extraction campaign |
| Model | Three-stream fusion, exact-size RoPE local/performance hierarchy, overlap stitching, attentive pooling and task heads | Actual forward/backward, padding/overlap tests and CUDA smoke fitting |
| Training | Group MIL, balanced loss, valid contrastive positives, consistency, accumulation/checkpointing, source snapshots, resumable seeds | Full three-seed campaign is user-launched |
| Structure | Independently reviewed manifest loader and masked task-loss wiring | No reviewed task manifest supplied; default outputs unavailable |
| Basic evaluation | Known/unknown scopes, group metrics, failures in denominators, train-only references and empirical calibration | Only bounded selection mechanics evaluated here; final/OOD remain sealed |
| Novelty | Fit-only class-cross-fitted training command and logistic ranking implementation | Full campaign and independent operating thresholds not run/fitted |
| Discovery | Explicit screened observation storage, mutual-neighbour components and stable snapshot IDs | Experimental groups; artist/stability/promotion research gate remains closed |
| LLM | Eight schema-controlled read-only tool interfaces, local chat protocol, limits, numeric/ID/decision checks, repair/fallback | Protocol tests use controlled responses; actual Qwen weights/service not launched |
| Feedback | Staging, provisional names, withheld/alias protection, screened replay/distillation, regression, activation, rollback/withdrawal | Real tensor optimisation tested separately; transaction/refusal fixtures passed; no real feedback update |
| Studio | Loopback/token boundary, upload/jobs/cancel, saved results, playback, pitch plot, evidence questions and learning controls | HTTP and static checks; browser host unavailable |

## Initial profile choices relative to the design

The first admitted backbone is the already pinned MERT control, not an unverified MuQ installation. MuQ and its inspected source/checkpoint revisions remain documented candidates. New encoders require a separate admitted protocol, cache and release. Cached acoustic arrays are referenced in place; they are not duplicated into another audio/feature corpus.

Existing V2 acoustic contours are reused with checksummed provenance. Their approximately 46-ms observation spacing is disclosed: the runtime profile allows a 60-ms interpolation gap, while the original design proposed 20 ms for higher-rate observations. No interpolation crosses unvoiced or larger gaps. This is a separately hashed experimental representation, not an increase in the source contour's independent resolution. New single-file contours are written under V3; no V2 cache is modified. Supplied Saraga pitch/tonic is never an inference input or promoted to gold.

The 32-channel melody and 128-channel rhythm streams align to a 100-Hz nominal grid, then downsample to 25 Hz. The initial rhythm path uses recording-level gain-limited RMS normalisation; MERT retains its own pinned level policy. Backbone frame centres are nominal 20-ms-offset timestamps; exact receptive-field-centre validation is not claimed. Explicit real-duration masks and overlap weights prevent padding or duplicate context from creating extra audio support.

Phrase proposals are currently fixed five-second chronological bins, with gaps retained. Reviewed boundary losses can be fitted, but using learned boundaries for phrase segmentation remains a separately validated change. Whole-performance labels do not become gold phrase labels. Optional section/role estimates are emitted only with supplied reviewed training targets; named theka/lehra claims remain unavailable without their independent validation gate.

The reference 61-class custom model matches **18,648,046 parameters**. A binary smoke model has 18,632,942 because its cosine class weights have two rows. RoPE adds no learned parameters. All custom weights are fitted independently of the frozen encoder. Masking after every convolution prevents bias activation in padding from contaminating real frames.

The runtime uses two groups per microbatch, accumulation to 32 groups, rotating at most two assets per group and up to eight contexts per training asset. Complete group evidence is used in selection/calibration/inference. Checkpointing is enabled. This is a conservative workstation profile, not measured full-run throughput. Raw waveform augmentation and encoder-adapter trials are not implemented/enabled by this first profile.

## Uncertainty and evidence

No identity can enter `supported_known` in this release: independent policy-validation/release-audit data are absent. Class rankings and novelty outputs remain comparative. Empirical temperature/residual calibration does not establish conformal coverage or universal unknown detection. Unknown evaluation identities stay outside known-class denominators, and candidate/group descriptions do not assert a newly discovered raag.

Training memory requires complete fitting-parent coverage. Queries exclude their own checksum/parent component. Memory, calibration and novelty identities participate in analysis IDs; mismatches cannot silently change an existing result. New concept and feedback releases remain provisional. An embedding update rebuilds reference memory; an older novelty detector is not inherited by a changed target release. Discovery refuses mixed-release vectors.

Live retrieval exclusions use known checksum/parent identities. An unregistered re-encode has not established independence merely by passing prediction; its conservative fingerprint screen occurs before discovery/learning admission. Do not treat a live nearest neighbour as certified independent evidence. Existing handpicked overlap components remain excluded by the inherited corrective overlay.

Prediction views and tool packets omit evaluation truth and filename labels. Protected analyses and reasoning traces stay nonlearning. The LLM receives typed measurements rather than raw audio. It cannot fit, publish, activate or override identity decisions. Numeric/identifier checks reduce some errors but cannot prove semantic musical grounding; expert review and real model evaluation remain necessary.

## Learning implementation

Raag-label consolidation accepts whole-performance intervals only. New labels are explicitly provisional; existing/withheld/near-alias names are refused as new concepts. Section/Sa/role notes remain staged records until separately reviewed task supervision is supplied. They cannot change musical truth through ordinary raag consolidation.

Before candidate fitting, audio/analysis/feature integrity, protected listing stability and conservative source fingerprints are checked. Original fitting groups and previously approved feedback replay alongside new groups, with a 75/25 old/new loss-mass target. The previous ensemble supplies temperature-2, weight-0.5 old-class distillation. New labels have no inherited calibration support.

Candidate references and calibration are rebuilt. A development accuracy or macro-recall drop greater than two percentage points, an evaluation failure, opt-out, changed feedback state or changed active parent prevents activation. Active pointers and feedback statuses update in one SQLite transaction. Rollback cannot reactivate withdrawn evidence. Withdrawal of active examples requires an unaffected rollback or clean retraining; deleting a row is not weight unlearning.

## Verification scope

The build includes focused tests of exact model counts, real gradients, numeric fitting/reload, distillation, sample masks and overlap, interpolation gaps, tiny calibration, scope denominators, novelty/discovery primitives, LLM protocol/refusal/fallback, source integrity, partial-preparation refusal, single-writer behaviour, staged protection, activation/regression/opt-out/rollback/withdrawal, Host/token/jobs/range playback and cancellation.

Real bounded CUDA smoke results and HTTP checks are recorded in `run_summary.json`. Fixture learning transitions are not evidence of active-learning efficiency. No new benchmark accuracy, performer independence, reviewed melody quality, named-pattern detector or deployable unknown-recognition quality is claimed. The inherited V1/V2 test suite was run alongside V3 to check that reuse did not break earlier software.
