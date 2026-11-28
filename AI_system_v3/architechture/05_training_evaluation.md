# Training and evaluation protocol

This is a future experiment specification. No extraction, fitting, new external predictions or final-test access was performed in this design task. Existing V2 numbers are comparison evidence, not V3 results. [Numeric defaults](../configs/design_v0_1.json) are versioned before implementation runs.

## Phased training

| Phase | Fit data and objective | Stop condition |
|---|---|---|
| T0 manifest/quality | Role feasibility, annotation provenance, independent pitch/Sa development reference | No unresolved eligibility crossing; reviewed references available for claimed tasks |
| T1 frozen controls | Existing V2 control, frozen acoustic linear head, melody-only sequence model | Reproducible group-level controls with all failures counted |
| T2 hierarchical perception | Frozen backbone; local/performance model with masked supervised tasks and consistency | Improves predeclared internal selection objective without unacceptable evidence regressions |
| T3 open-world meta-model | Fit-only cross-fitted known/held-out concept episodes | Novelty score robust to known style/noise negatives on development episodes |
| T4 limited encoder adaptation | Optional last-four-block rank-8 Q/V adapters; same task objectives on fit groups only | New protocol beats frozen control across seeds; re-extraction/recalibration required |
| T5 policy/calibration | Frozen ensemble, tool/refinement policy and aggregation; calibration_fit then policy_validation | Valid uncertainty records and adequate scope-specific support |
| T6 release audit | Complete frozen pipeline, including LLM policy, on untouched release_audit | Report performance, coverage, novelty and groundedness with uncertainty |
| T7 learning episodes | Separate development support/query chronology and authorised fixture updates | New-class gain and forgetting measured against random-review/replay controls |

Historical original final/OOD tests stay sealed through T0–T7. Any eventual final protocol is a separate authorisation and immutable run. Repeated V3 model selection cannot use handpicked external errors as tuning targets. If external development is rerun later, freeze choices first, report the reuse and every recording/failure, and retain the complete 61-class comparison unless a separately reported roster was predeclared.

## Learning objective and weak labels

For observed task labels, use:

`L = L_performance_raag + 0.2 L_supcon + 0.3 L_section + 0.3 L_roles + 0.1 L_boundary + 0.1 L_rhythm + 0.1 L_consistency`.

Raag CE with label smoothing 0.05 applies to the recording/parent aggregate. For parent groups containing unordered clips, pool each clip independently and aggregate valid clip evidence; never concatenate them as continuous phrases. Whole-performance labels do **not** become phrase labels: default phrase CE weight is zero. Reviewed phrase labels can enable a separately versioned masked auxiliary loss. Known phrase scores in the UI remain estimates until independently evaluated.

SupCon uses reviewed/eligible same-concept positives from different parent groups, temperature 0.1. Where independent positives do not exist, use within-source augmentation consistency, not a false claim of cross-performance contrastive support. Hard negatives include reviewed confusable concepts; broad/compound identities must not be treated as contradictory merely from spelling. [Supervised contrastive learning](https://arxiv.org/abs/2004.11362) motivates the objective; its image benchmark scores are not transferable to raags.

Section CE, role masked BCE, phrase/section boundary event losses and rhythm losses use explicit task masks. Missing labels contribute neither negatives nor denominators. Rhythm combines masked event BCE with Huber loss for log tempo/density where valid. Enable quality-head loss (initial extra weight 0.1) only for outputs with reviewed targets; otherwise quality gates rely on deterministic observations and disclose unavailable learned quality. Never train a quality model on its own asserted correctness.

Augmentation consistency compares separate views of the same fit source, using stop-gradient target embeddings or symmetric cosine distance. Initial augmentations: gain ±6 dB under peak cap, mild EQ ±3 dB, up to 10% time masking and pitch-preserving time stretch 0.9–1.1 with remapped timestamps. Joint pitch/Sa transposition up to ±3 semitones is an ablation because accompaniment/timbre artefacts can matter. No augmentation joins unrelated clips or assigns new musical notes/ornaments as gold. Synthetic noise/mixes support robustness tasks, not new verified musical labels.

At this dataset size, use fit-data augmentation consistency before any masked-latent pretraining experiment. Domain self-supervised adaptation, if later warranted, uses fit-only audio and a new experiment; neither selection/calibration nor unlabeled protected audio is free pretraining material.

## Optimisation defaults

AdamW; custom-module learning rate 3e-4; optional adapter LR 1e-5; weight decay 0.01; gradient-norm clip 1; 10% linear warmup then cosine decay. Maximum 100 epochs; early-stop patience 15. Task dropout 0.1. BF16 only on supported hardware, with fp32 reductions for normalisation, metrics and calibration. Preserve installed CUDA Torch in the root environment.

Effective batch is 32 parent groups, balancing concepts, parents and assets; sample at most 16 chronological phrases per group during training. Microbatch initially four 30-second contexts, with accumulation and masked MIL aggregation to achieve the group batch. Profile memory and explicitly log any batch/precision changes. Cropped training is a declared augmentation; calibration/audit/inference run the complete valid performance with fixed aggregation. Do not count sampled phrases as independent performances.

Three seeds 2026/2027/2028 are predeclared. Select a model family by mean selection macro recall, then development-unknown AUROC, then smaller trainable size; earliest epoch breaks within-member ties. Missing unknown evaluation makes that tie-break unavailable, not zero. Use the fixed mean-logit ensemble of the selected family, then fit **one temperature on complete group-level logits** from calibration_fit. No window-level temperature changes can silently alter aggregation. Report calibrated/uncalibrated selection results distinctly.

All feature scalers, known weights, centroids and reference indexes are train-only. Prototypes cannot contain selection, calibration, audit, handpicked, protected-final or same-query examples. The novelty logistic model is fit from explicitly cross-fitted fit-only episodes, not current evaluation scores. Record source/role/protocol hashes, seeds, package versions, code and numeric payload checksums with every run.

## Bounded experiments

| Experiment | Comparison | Question |
|---|---|---|
| E01 | V2 pitch model vs frozen acoustic linear control | Does the new split/measurement pipeline reproduce a usable baseline? |
| E02 | Melody local sequence vs 724-D summaries | Does retained phrase order help? |
| E03 | Add performance hierarchy | Does longer context improve performance and conflict localisation? |
| E04 | MuQ vs pinned MERT, same head budget | Which representation helps this domain and unknown-class generalisation? |
| E05 | Melody-only / acoustic-only / rhythm-only / fused | Are improvements musical, or shortcut associations? |
| E06 | Single Sa vs three hypotheses; Melodia vs gated vocal challenger | Does uncertainty handling improve recognition when estimation is wrong? |
| E07 | Frozen vs specified adapters | Is encoder adaptation useful given the available independent data? |
| E08 | Maximum-score threshold vs cross-fitted novelty model | Does novelty handling separate new concepts from familiar style shifts? |
| E09 | Deterministic / LLM explanation / LLM refinement | Does the LLM improve evidence usefulness or acoustic decisions? |
| E10 | Random review vs uncertainty+diversity; replay vs replay+distillation | Is learning efficient and does it retain old concepts? |

Run sequentially, saving negative results. Do not search every combination. Limit initial family selection to E01–E04; later changes get separately versioned study plans and fresh/declared development budgets. A three-seed result does not make an overused selection set independent.

## Evaluation units and metrics

| Capability | Primary units and measurements |
|---|---|
| Familiar raags | Parent/performance top-1, top-3, macro recall, macro F1; class/artist/source support; full-roster and declared supported-subset results |
| Selective identity | Accepted precision and coverage together; exact uncertainty intervals; counts per class and duration/source/quality stratum |
| Unknown handling | Unseen-concept false acceptance, known false rejection, AUROC/AUPRC and open-set classification curve; fixed operating point |
| Discovery | Parent-level B-cubed F1, adjusted Rand index, known false-split and novel false-merge rates; no chunk inflation |
| Structure | Matched boundary F1 at 0.5/3 seconds, segment IoU, section macro F1, overlapping-role macro F1 and label availability |
| Pitch/Sa | Independent reference pitch/chroma/voicing error, octave errors and tonic cents error by lead source; never estimator agreement as gold |
| Learning | 1/2/5/10-shot group-disjoint query accuracy, forgetting by old class, expert minutes per gain and review-strategy controls |
| LLM | Evidence-ID/numeric/span validity, expert-audited semantic support, unsupported named claims, useful questions, tool compliance and latency |
| Runtime | Decode/feature failure counts, complete-file latency, real-time factor, peak RAM/VRAM/disk, reproducible cache hits |

Keep performance denominators intact on failure. Report correlated chunk metrics separately. Confidence resampling uses parent/artist components as appropriate, not windows; small support gets exact counts and prominent uncertainty. Bootstrap cannot manufacture missing artists. For mixed works, assess time-varying annotated regions separately; a single folder label does not validate mixture detection.

Every metric records its experiment/profile and evaluation scope. Only identities present in that episode's fit label set enter known closed-set denominators; withheld identities are scored in unknown scope. Keep all failures in their appropriate scope and publish counts of excluded/unseen identities. Full-roster means the declared trained roster, not a relabelling of withheld concepts as known.

## Targets and promotion

The initial **research targets**, not guarantees or measured outcomes, are macro recall ≥0.75 on a new eligible known-development cohort; accepted precision one-sided 95% lower bound ≥0.90 at coverage ≥0.50; unknown false-acceptance upper bound ≤0.10; section boundary F1 ≥0.80 at three seconds; reviewed-role macro F1 ≥0.80; discovery B-cubed F1 ≥0.75; valid evidence references 100%, expert-audited claim support ≥95%. Report unmet targets rather than weakening them after results.

Use a minimum of 30 accepted independent release-audit groups before an aggregate precision claim. For example, 30/30 correct gives a one-sided exact binomial lower bound about 0.905; one error changes the bound and may fail. This is a sample-size illustration, not a plan to collect only easy accepted examples. All audit inputs count toward coverage. Zero false accepts on 30 unknown audit groups gives an upper bound about 0.095; it says nothing about arbitrary unseen raags or domain shifts. Per-class or multiple-stratum claims require additional support and predeclared multiplicity control (Holm-adjusted tests), not the aggregate bound copied to every label.

If independent data are inadequate, release an explicitly experimental candidate/evidence tool without supported-identity claims. Do not disable uncertainty solely to make the demonstration return a raag. Independent per-class recognition cannot be guaranteed for all 61 classes from the current Saraga support.

Mechanics gates: source/protocol checksums match, role disjointness, no protected reference/discovery leakage, temporal masks/aggregation identity, honest missing-task outputs, adversarial LLM grounding cases, withdrawal/rollback integrity and full-file cancellation. A feature-cache or policy change reruns affected calibration/audit gates. Existing earlier reports stay unchanged.
