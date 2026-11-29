# V3 readiness assessment — 29 November 2026

Historical assessment before the subsequent fixes. See the [002 pipeline guide](pipeline_002.md) for the corrected contrastive recipe, prepared pilot and newly implemented downstream code; this report preserves why those changes were needed.

**Assessment: a smoke-tested frozen-MERT research implementation, suitable for a controlled pilot after the contrastive-training correction below. The full intended musical/open-world/LLM pipeline is not ready for an unattended end-to-end campaign or deployment.** Earlier “training-ready” status refers to the reduced reference profile, not encoder fine-tuning or completed musical capabilities.

This assessment changes no runtime settings, source code, model, source roles or raw originals. Full training remains unstarted. Tests and two bounded numerical/audio probes were run; neither probe estimates musical accuracy.

## Component assessment

| Component | Readiness | Remaining work or evidence |
|---|---|---|
| Registry and source protection | Working in current populated workspace | 1,802 assets; 332 fit/28 selection/29 calibration/21 unknown groups. Protected external listing/checksums match; eight excluded components remain under the inherited overlay. HF artist uncertainty remains. Full original-source rehash is deferred to preparation/fitting gates. |
| Features and chronological hierarchy | Smoke and bounded long-performance mechanics passed | Complete preparation of the main profile has not run. Automatic melody/Sa lacks an independent reviewed quality reference. Backbone timestamps remain nominal. |
| Custom-layer training on frozen MERT | Runnable, with a material objective gap | Default contrastive term is identically zero. Correct the sampler/microbatch or explicitly remove that objective in a new version before the main experiment. |
| MERT/MuQ encoder fine-tuning | Unavailable | MERT is frozen; configuration rejects enabling the adapter trial. MuQ remains an unadmitted challenger. Neither is end-to-end fine-tuning ready. |
| Internal known-class evaluation | Implemented basic metrics | Selection covers 23/61 fit concepts; calibration covers 24/61. These are development reports, not independent release testing. |
| Handpicked batch evaluation | Missing V3 adapter | Individual raw-audio analysis works, but CLI evaluation admits only selection/calibration_fit/development_unknown. Needs a versioned external manifest, label-blind batch runner and whole-performance metrics. |
| Section/role/rhythm/quality tasks | Supervision hooks only | No reviewed task manifest; no task-specific evaluation suite/validated detectors. Fixed five-second proposals remain in use. Alap/theka/lehra and learned phrase boundaries are not trained capabilities. |
| Novelty/discovery | Experimental implementation | Full cross-fitting has not run. No fitted operating threshold or accepted-unknown policy. Basic evaluation does not measure novelty-detector operating performance; dedicated known/unknown metrics are still needed. Grouping is provisional. |
| Accepted identities | Intentionally unavailable | Registry reports zero policy-validation/release-audit groups; the runtime keeps acceptance disabled. New roles, a validated decision policy and independent audit evidence are required. Running train.sh does not enable this automatically. |
| Local LLM | Client/tools tested with fixtures | Actual Qwen3-32B deployment, serving dependency compatibility, reviewed theory coverage and musical groundedness remain unvalidated. BF16 service needs larger hardware than this 12-GiB GPU. |
| Continual learning | Numerical/transaction mechanics tested | No real reviewed learning episode or independent retention/new-concept evaluation has run. |

## Material training finding: contrastive learning is inactive

`train_groups_per_step` is two. `supervised_contrastive()` compares only those two group embeddings; accumulation to 32 does not expand its comparison set.

- Different labels: neither sample has a positive, so the term is zero.
- Same label: the sole other sample is both the positive and the entire denominator; its log probability is zero, so the term and its gradient are zero.

A direct numerical probe confirmed zero loss and zero gradient for both cases. The default recipe therefore learns through cross-entropy and consistency, with optional reviewed task losses, but receives no supervised contrastive signal. The existing tests did not require a useful positive-and-negative default microbatch. A correction should include a test with independent same-class parents plus a competing class and nonzero gradients. One option is a parent-aware four-group sampler where sufficient class support exists; sparse single-parent concepts need explicit handling. Any corrected experiment requires a new runtime/release version.

## Data feasibility

- The 61 concepts have only 332 fitting parent groups: 11 concepts have one parent, four have two, and 46 have at least three. An 18.65M-parameter hierarchy is a substantial overfitting risk with this support; frozen pretrained features do not establish generalisation by themselves.
- The admitted 1,802 assets total approximately 41.31 asset-hours, with a maximum duration of 3,985.70 seconds. None exceeds the two-hour runtime cap. This is duration inventory, not a new duplicate-independence claim.
- A float16 melody/rhythm payload estimate is 4.43 GiB before compression, metadata and any newly encoded acoustic arrays. The machine currently has about 90 GiB free. This is not a completed extraction/quota benchmark.
- Use the existing V2 result as a control and add predeclared V3 ablations/simpler controls before drawing conclusions about the hierarchy. More compute does not replace independent parent/artist diversity or reviewed task labels.

## Handpicked validation/testing recommendation

The user recommends `data/test_ver1_handpicked` for validation/testing and describes each performance as a single raag. Preserve these as user-provided whole-performance labels; this audit does not expert-verify them.

The existing inventory contains 20 performances/20 evidence groups across seven labelled concepts, totalling 10.7448 hours. Lengths range from 6.81 to 58.67 minutes; median 26.51 minutes. All seven label IDs occur in the fit roster. Frozen configuration mappings remain administrative label mappings, not new musical verification.

This is useful **external development validation** for long-performance known-raag ranking. It was explored by earlier STFT/V1/V2 work, so it cannot become a pristine blind test merely by splitting it now. The same performances must not both select settings and supply an independent final accuracy claim. If a prospective subset is reserved now, disclose the previous exposure and group related performances before splitting. Keep original sealed final/OOD tests separate.

For a V3 external runner: freeze a new manifest/protection version, reuse and verify the existing overlap overlay, keep labels out of prediction and keep all 61 candidates available, aggregate whole performances, report top-1/top-3/macro recall/support/failures by group, and count no training/reference/learning admission. Do not use the seven-folder roster as the classifier candidate list. These labels do not validate within-performance sections, theka/lehra, F0/Sa, or unseen-concept rejection. Use separate held-out-concept episodes for novelty evaluation.

## Checks performed in this assessment

1. `.venv/bin/python3 -m pytest -q AI_system_v3/tests AI_system_v2/tests AI_system/tests`: **98 passed in 6.35s**. `pip check`: no broken requirements.
2. Current status: main `raag_v3_001` has no trained model, no complete preparation manifest, LLM disabled, supported identity disabled. Source-protection listing/checksums match the frozen audit.
3. Default-sized synthetic CUDA microbatch: 61-class/18,648,046-parameter model; two parent groups, two assets/group, eight 750-token contexts/asset plus eight consistency contexts; BF16/checkpointing; forward/backward/AdamW completed with finite loss. Peak allocated 1.2260 GiB, reserved 1.2344 GiB, 1.2232 seconds. This isolates custom-model training resources; it excludes the frozen encoder, full epoch IO, selection, ensembles and learning teachers, and supplies no accuracy evidence.
4. One complete protected external performance (408.4855 seconds): actual raw CUDA MERT extraction, 27 chronological contexts, 19,962 overlapping valid frames stitched to 10,212 frames, finite hierarchy outputs spanning nominal 0.02–408.46 seconds. Elapsed 7.4682 seconds in this existing workspace/cache state. Hierarchy weights were explicitly untrained and ephemeral; no labels were passed to the model, no classification metric was computed, no weights were saved and no learning occurred. This verifies one long-file path, not the longest recordings or corpus-wide performance.

Local receipts are in ignored `AI_system_v3/artifacts/readiness_20261129/`. Original source audio remains read-only. No full preparation, training campaign, final/OOD evaluation, actual Qwen run, new benchmark or real feedback consolidation was launched.

## Next sign-off sequence

1. Correct and test the default contrastive objective/sampler, or explicitly declare a non-contrastive baseline under a new profile.
2. Add the versioned handpicked evaluator and freeze its development-versus-reserved role policy before examining V3 accuracy.
3. Run complete preparation, then a one-seed short real-data pilot with useful class/parent diversity, a small internal validation set and bounded long-performance validation. Check loss behaviour, class collapse, throughput, resume and baseline comparison before three seeds/100 epochs.
4. Pursue structure supervision, encoder adaptation, novelty acceptance and actual LLM grounding as separate evaluated capabilities. They are not unlocked by the core recognition training command.
