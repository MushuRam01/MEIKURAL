# Open-world recognition and continual learning

The design separates classification, unknown detection, category discovery and incremental learning. Each needs its own evidence and evaluation. Open-world category-discovery research supplies a useful framework, but its published vision results are not raag performance claims. [OpenGCD](https://arxiv.org/abs/2308.06926).

![Learning lifecycle](../diagrams/04_learning.svg)

## Known-concept evidence

For a performance embedding z, keep up to three class subcentroids fitted only from eligible training parent-group embeddings, with at least two parent groups per subcentroid. Default to one centroid for sparse classes. Fit cosine class weights, scaler and any metric transforms on fit data only. Keep individual reviewed/training phrase exemplars and source provenance; a centroid is not a replacement for playable evidence.

Use three independently seeded task heads for score means and predictive disagreement. Shared frozen features make their uncertainty correlated; disagreement is a heuristic, not a posterior over all musical possibilities. Retrieve exact cosine neighbours from distinct eligible parent components, excluding query source, known duplicates and related encodes. Report reference support as parent-group counts; credited-musician split groups do not collapse all training references into one neighbour.

Known support tiers:

| Tier | Meaning | Serving behaviour |
|---|---|---|
| `known_supported` | At least three training parents, artist diversity reviewed where available, sufficient independent policy/audit support and passing gates | May emit accepted identity within its audited scope |
| `known_provisional` | A named trained concept with thin, unresolved or unaudited support | Show ranking and examples; do not imply supported identity |
| `knowledge_only` | Reviewed description/reference identity without fit examples | Explicit knowledge-assisted hypothesis, separately evaluated |
| `unresolved_group` | Recurrent unfamiliar observations awaiting adjudication | Stable provisional ID and descriptive similarities, no asserted raag name |

Three parents is an entry requirement, not statistical proof of reliability. Keep all 61 baseline labels eligible in the full-coverage comparison. Also report a predeclared support-qualified subset with its exact roster and coverage. Never inflate accuracy by silently removing difficult/sparse classes from the denominator.

## Novelty detector and calibration

Build a four-feature novelty detector from minimum class-centroid cosine distance, negative top-two logit margin, ensemble predictive disagreement and distinct-parent neighbour label disagreement. Standardise and fit a small L2 logistic model using **fit-only cross-fitted leave-concept-out episodes**. Each fold's acoustic model excludes its novel-query identities entirely, including self-supervised adaptation. Known queries are held-out parent groups. Do not compute “novel” examples from a full model already trained on their identities. Store fold ancestry and aggregate one observation per parent group.

The logistic score is a novelty ranking, not a universal probability that a new raag exists. Select detector recipe and quality policy using separate development episodes; fit operating thresholds on policy_validation, then audit the fixed policy independently. Quality failure is a separate branch rather than positive novelty training data. Noise, new instruments, known-raag ornamentation and intentionally wrong Sa are hard negative novelty controls, not automatically unseen classes.

After model, deterministic aggregation and adaptive tool policy are frozen, fit temperature and split-conformal sets on calibration_fit at recording-group level. For n independent/exchangeable calibration units, use rank `ceil((n+1)*(1-alpha))`, alpha 0.1; if rank exceeds n, the set is uninformative rather than spuriously certain. Group/source dependence, sparse per-class support and distribution shift limit interpretation. Prediction sets provide candidate uncertainty; they do not establish open-world rejection. [Conformal risk-control context](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html).

Do not reuse calibration_fit to choose the model, novelty recipe or LLM analysis policy. Policy_validation chooses quality/acceptance/novelty cutoffs, while release_audit supplies fixed-policy precision/coverage/unknown error estimates. Repeated releases need refreshed audits or a declared sequential evaluation protocol; repeatedly consulting the same “audit” makes it development data. Per-class claims require sufficient class-specific support, not a global guarantee copied to every label.

## Decision states and precedence

1. Invalid/corrupt/decode failure → `analysis_failed`; do not manufacture a ranking.
2. Too little usable evidence or contradictory/unresolved Sa/lead estimation → `insufficient_evidence`; retain valid descriptive observations.
3. Reliable but inconsistent temporal evidence → `ambiguous_or_mixed`; `mixed` remains a hypothesis until that task is validated.
4. Stable evidence beyond the frozen novelty cutoff → `unfamiliar_candidate`; opt-in eligible material may be offered for provisional grouping.
5. Adequate known evidence but sparse/unreviewed class support → `known_candidate_unvalidated`.
6. Multiple plausible known identities → `ambiguous_known`.
7. A singleton known candidate passing quality, novelty, class support and independently audited acceptance gates → `supported_known`.

Quality/support/novelty flags remain visible even when one status takes precedence. A knowledge-only explanation cannot bypass those acoustic gates. Threshold values in the design JSON are deliberately null until the designated development protocol fits them. Inference must refuse acceptance when a required threshold/calibration record is absent.

## Provisional discovery

Only opted-in `eligible_unresolved` recordings enter discovery storage; protected evaluations never do. Aggregate phrase/performance embeddings into one parent-level observation, preserving interval and chronology boundaries. Build a mutual 10-nearest-neighbour cosine graph, with an edge cutoff selected on development grouping tasks. Connected components are **review candidates**, not new classes. Inspect weakest links and bootstrap 20 parent-level resamples to detect chaining/instability. A stable-core fraction of at least 0.8 is an initial review-priority target, not a validity theorem.

Require at least five independent parent groups and at least two reviewed principal artists before suggesting that a group may represent a new raag concept. If artists are unresolved, keep a descriptive group and explicitly withhold an artist-diversity claim. Sparse/single observations remain in an unresolved queue. Missing support never silently falls back to chunk clustering. Compare a proposed group with known class exemplars and known-style-shift controls before asking for a name.

Reviewers can merge, split, label familiar, label non-raag/noise, mark mixture, name provisional concept or defer. Record the original partition, evidence, reviewer and reversal links. Provisional IDs survive renames; merges/splits preserve ancestry. Embedding-model changes create a new graph snapshot and explicit mapping suggestions, never overwrite old memberships. Report clustering errors that split known identities or merge different ones.

## Learning transitions

| Event | What may change | What may not change |
|---|---|---|
| Save eligible observation | Review/discovery memory | Classifier weights and calibrated identity |
| Reviewer confirms label/boundary/Sa | Staged annotation with provenance | Raw source, historical results and eligibility |
| Reviewer approves provisional name | Concept registry status | Independent support/calibration claims |
| User authorises consolidation | Candidate data overlay and training job | Active release until gates pass |
| Candidate passes and activation is authorised | Atomic active-release pointer | Historical release bundle |
| Rollback/withdrawal | Pointer and feedback eligibility for future releases | Past audit trail |

Initial few-shot admission uses a provisional prototype from eligible reviewed support examples. This allows comparison immediately without pretending that a reliable classifier has already been learned. Score few-shot gains using separate query parents/artists; no query enters centroids. Promotion requires reviewed identity, sufficient independent support and calibration/audit evidence. The LLM may suggest a question or label candidate but has no registry publication authority.

## Consolidation and forgetting control

Default update fits task heads while the acoustic encoder remains frozen. Use replay batches with 75% old eligible groups and 25% newly reviewed groups, balanced across old/new classes, parents and assets. If new support is tiny, limit repeated draws and disclose effective sample size. At this corpus size replay all eligible old groups, rather than silently selecting a tiny memory. Replay/distillation are established directions for class-incremental retention, not proof of benefit here. [iCaRL](https://arxiv.org/abs/1611.07725).

Candidate objective adds old-class distillation at temperature 2 and initial weight 0.5 to supervised/structural losses; restrict it to replayed eligible data and mask new class logits appropriately. Compare replay-only versus replay-plus-distillation on development learning episodes. Self-generated labels do not become reviewed truth. New concepts do not inherit old-class calibration support. Sa/section/role feedback fits the relevant task only after its own reviewed-reference gate and explicit update scope; ordinary raag-label consolidation cannot silently enable those tasks.

Every candidate replays regression fixtures, recalibrates using allowed nonfit roles, rebuilds training memories, and checks old-class macro recall/accuracy, unknown false acceptance, section/role quality and claim grounding. Initial permitted development drop is at most two percentage points; report confidence and sample sizes, not merely a pass bit. An improved new class cannot hide a large old-class regression through pooled accuracy.

An encoder/embedding update additionally invalidates every centroid, neighbour index, cached embedding, novelty detector, cluster partition and embedding-dependent calibration. Re-extract and rebuild under new hashes before activation. No mixed-version vector memory. A transaction rechecks permissions, feedback withdrawal state and active parent release immediately before publication. A failed job retains an inactive candidate with its failure report.

Withdrawn evidence is excluded from new releases and retrieval. To unlearn an active example, retrain from the eligible base/replay snapshot without it; deleting a database row is not weight unlearning. Until a clean release is active, clearly mark affected releases and offer rollback to an unaffected one. Data deletion rights and audit retention need a documented policy for any future multiuser deployment.

## Learning measurements

Initial acquisition policy proposes at most ten review items per batch. Filter by opt-in, permissions, real audio coverage and the fixed quality gate; deduplicate by parent. Reserve five places for ambiguous familiar candidates and five for unfamiliar observations/groups, returning fewer when a pool is empty. Rank each pool by its relevant uncertainty/novelty score, retain at most 50 parent candidates, then select greedily by maximum minimum cosine distance to already selected/recently reviewed embeddings. Use score then stable ID for ties; do not join embeddings from different releases. Quality failures request better audio through a separate queue rather than consuming raag-label review slots. Ask about the shortest relevant passage with its surrounding context, retaining the whole-performance identity distinction.

This is a proposed practical policy, not estimated information gain or proven optimal acquisition. Freeze its pool/budget/tie rules before comparing it to random acquisition at the same expert-time budget. Persist what was eligible and shown, including declined/deferred questions, so selection bias and annotation cost are measurable.

Evaluate 1/2/5/10-shot support where enough independent parents exist, new-class accuracy, old-class forgetting, false novelty on familiar styles, cluster merge/split quality, and expert minutes per improvement. Compare uncertainty+diversity selection with random acquisition at equal reviewed time and independent query sets. Measure the full evolving pipeline after each version; passing fixture tests is not evidence of sample-efficient learning.
