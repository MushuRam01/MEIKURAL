# Architecture decisions, risks and traceability

## Decisions

| ID | Decision | Reason and reconsideration trigger |
|---|---|---|
| A01 | Hierarchical acoustic + melody + rhythm perception | Retain phrase order and performance context; simplify if no gain over frozen small controls |
| A02 | Freeze initial pretrained encoder; MuQ candidate, pinned MERT control | Independent core data are small; adapters follow measured benefit, not compute availability |
| A03 | Keep three tonic hypotheses and explicit missing/quality evidence | One wrong pitch class can affect all relative melody; validate alternatives before claiming improvement |
| A04 | Separate section, role, rhythm and raag axes | They overlap and depend on performance format; never force one universal section list |
| A05 | Group-level MIL and task masks | Whole-performance labels and missing task annotations are weak supervision |
| A06 | Distinct known recognition, novelty scoring, discovery and learning | Low confidence cannot establish a new raag; group identity needs review |
| A07 | Three small head seeds sharing frozen features | Measure instability at affordable cost; correlated ensemble is not universal uncertainty |
| A08 | Local Qwen3-32B with bounded read-only tools | Make reasoning interactive and evidence-backed without a paid dependency; model utility must beat simpler reporting |
| A09 | Deterministic acoustic decision authority | Prevent text fluency, filename labels or tool prompts from changing calibrated acceptance |
| A10 | SQLite/files/exact search first | Corpus size does not justify distributed memory infrastructure; upgrade after measured contention/scale |
| A11 | Separate calibration fitting, policy selection and release audit | Threshold fitting and an independent reliability claim must not use the same evidence |
| A12 | Full old-data replay and explicit versioned consolidation | Current corpus is small enough to replay; avoids unmeasured rapid forgetting and irreversible updates |
| A13 | New protocol for any encoder/projection/policy change | Memories, centroids, clusters and calibration depend on those identities |
| A14 | Metadata-only architecture publication | User requested design; trained capability and data acquisition remain later work |

## Alternatives considered

Training a foundation model from scratch is poorly matched to the small independently labelled core. More compute is better spent on cross-fitted episodes, careful controls and reviewed data. A large end-to-end audio-language model might become an evaluated challenger later, but attaching raw audio to a language model would bypass currently testable musical evidence and unknown-class controls.

A purely rule-based raag engine would overstate the completeness of available theory and phrase annotations. Reviewed theory is complementary evidence; acoustic temporal models still need to learn performance variation. A fixed softmax classifier alone cannot organise new categories. A vector database alone can retrieve neighbours but does not supply reliable novelty or meaningful musical names.

Source separation for every recording is expensive and can introduce pitch/role artefacts, especially across instruments. Start from original-mix estimates and independently test separation where the evidence indicates a need. A graph database or multiple autonomous LLM agents would add operational complexity without solving the current data/grounding problem. One coordinator with explicit tools is the reference design.

## Risks and open assumptions

| Risk or assumption | Effect | Response and unresolved gate |
|---|---|---|
| Few independent examples for many concepts | Overfitting, unsupported per-class recognition | Support tiers, smaller controls, new reviewed artist-diverse recordings; accuracy target may remain unmet |
| Unknown HF artists and cross-source repeats | Performer/recording leakage | Conservative grouping and separate exploratory profile; no automatic artist-disjoint claim |
| Saraga annotation quality/format variation | Wrong local supervision | Preserve raw values; review maps, unknown flags and sample boundaries |
| No independent pitch/Sa pilot yet | Wrong evidence can poison downstream learning | Reviewed reference campaign before acoustic quality claims or new bulk melody protocol |
| Sparse theka/lehra/role labels | Unsupported structural capability | Annotation budget and masked unavailable heads; generic repetition is not named lehra |
| Musical taxonomy disagreement | False label merges, broad/narrow conflicts | Canonical IDs, reviewer/context provenance, competing descriptions and explicit aliases |
| Novel style resembles novel raag | False discoveries | Known-style negative controls, multiple parents/artists, provisional review |
| Novel raags resemble known ones | False acceptance | Leave-concept-out development, separate policy/audit data and unknown error reporting |
| Adaptive LLM selects favourable passages | Miscalibration and confirmation bias | Fixed budgets/policy, counterevidence and full-duration denominator; calibrate full pipeline |
| LLM knows a held-out raag from pretraining | Misleading “never seen” claim | Distinguish task-fit absence from upstream exposure; theory-withheld versus theory-assisted studies |
| Model/prompt/version drift | Invalid cache/memory/calibration | Content hashes and atomic bundles; full dependent reindex/recalibration |
| Repeated audit use across releases | Optimistic reliability estimate | Fresh audits or declared sequential protocol; old audit becomes development when reused |
| Additional corpus access or rights unavailable | Expected data expansion fails | Saraga-first baseline still buildable; do not count restricted files as acquired |
| Abundant compute is not locally provisioned | Deployment plan exceeds machine | Resource plan is an estimate; benchmark actual target profile before locks/throughput claims |
| Whole-song or mixed labels hide local changes | Incorrect phrase or mixture explanations | Aggregate MIL, reviewed local labels and separate mixture evaluation |

## Requirement traceability

| User need | Architecture response | Evidence of success |
|---|---|---|
| Good familiar-raag accuracy | Temporal hierarchy, balanced fit, small controls, support tiers | Parent-level known metrics and acceptance precision/coverage |
| Never-trained raags | Novelty detector, knowledge-only hypotheses, unresolved groups | Unknown error, discovery quality, concept-isolated episodes |
| Separate unfamiliar categories | Stable provisional groups and reversible merge/split review | Cluster purity/recall, false known splitting and provenance |
| Aalap/theka/lehra evidence | Section/role/rhythm heads plus repeated-pattern evidence | Independently reviewed boundaries/roles and named-task support |
| Intelligent LLM interaction | Tool-directed comparison/refinement, theory retrieval, review questions | Groundedness, real tool validity, usefulness and measured refinement benefit |
| Strong learning | Few-shot prototypes, targeted review, replay/distillation, regression and rollback | Learning curves, expert minutes, forgetting and withdrawal checks |
| End-to-end system | Shared registry/clock, typed evidence, Studio, releases and diagnostics | Raw-audio-to-export and authorised learning lifecycle checks |

## Scope and decisions remaining

The architecture direction and initial numerical defaults are specified. Actual checkpoint runtime shapes, package locks, data access, task ontology mappings, reviewed reference availability, class support roster, feasible role snapshot, thresholds and attainable targets require implementation evidence. Null thresholds and unadmitted candidate checkpoints are intentional unresolved gates, not omitted settings to guess at runtime.

No user must approve each routine implementation choice. Material changes to evaluation roles, protected-data use, model consolidation or final-test access follow the existing explicit authorisation/versioning rules. The current design commit/push is already authorised.
