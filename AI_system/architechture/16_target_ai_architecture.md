# Target MEIKURAL architecture: learning raag evidence from raw audio

Proposed target, 28 November 2026. **Implementation update, 29 November: [prototype 17](17_system_implementation.md) and [the current application guide](../README.md) record what now runs and which scientific gates remain open.** This replaces the earlier speculative build order as the design reference; it does not replace frozen experiments or claim these blocks are implemented. Evidence for the redesign is in [the readiness audit](15_architecture_readiness_audit.md) and [the completed baseline](14_full_retrieval_results.md). Existing foundation code/caches are retained.

## Product contract

Given a local audio file of any positive length, the system should return **what it can support, where, why, and what it cannot yet establish**. The file may be classical Hindustani music, instrumental music, a Bollywood song, mixed material, speech or silence. Accepting these inputs does not imply validated recognition in every domain.

The user supplies audio only. Folder labels, artist names, supplied Sa/pitch annotations and song titles are never inference prerequisites. A film song may resemble a raag locally without having a single correct whole-song raag. Similarity cannot establish the composer's intent. Use “local resemblance to …” unless stronger annotated evidence supports an influence claim.

The product must support:

- A supported raag hypothesis, alternatives and playable passages, when reliable enough.
- Ambiguity among allied raags, weak local resemblance, changing/mixed material, unmatched music or insufficient audio.
- Reliable measured musical observations even when the raag is unmatched.
- User-controlled improvement from reviewed new recordings and interval annotations, with an off switch, staged changes, versioning and rollback.
- Deterministic structured results without an LLM. An optional language layer explains evidence and asks review questions; it cannot invent acoustic evidence or self-authorise learning.

“Unknown” means no supported concept in the current system, not proof of a newly discovered raag. “Mixed” requires reliable local evidence and validated transition handling, not merely a wavering classifier. A musical observation can be shared across several raags; it is not automatically identifying.

## Architecture and data flow

```mermaid
flowchart TD
    INPUT[Raw audio / approved corpus] --> REG[Identity, provenance, deduplication and role gate]
    REG --> AUDIO[Timed waveform, masks and quality observations]
    AUDIO --> ENC[Frozen music encoder: MERT initially]
    AUDIO --> PITCH[Predominant melody, voicing and pitch reliability]
    AUDIO --> SA[Recording tuning hypotheses and change evidence]
    PITCH --> REL[Relative-pitch contours, register and musical measurements]
    SA --> REL
    ENC --> STORE[Versioned evidence store: timestamps and validity]
    REL --> STORE
    STORE --> FIT{Approved learning snapshot}
    FIT -->|Learning roles only| TRAIN[Fit small heads and concept memory]
    TRAIN --> MODEL[Versioned learned concept models]
    STORE --> APPLY[Apply frozen concept models to query features]
    MODEL --> APPLY
    STORE --> RET[Search independent reference passages]
    STORE --> PHRASE[Match reviewed melodic phrases and shared/distinguishing features]
    KNOW[Curated musical knowledge and annotated passages] --> PHRASE
    APPLY --> LOCAL[Local hypotheses plus reliability and support]
    RET --> LOCAL
    PHRASE --> LOCAL
    LOCAL --> TIME[Duration-aware temporal inference on one real timeline]
    TIME --> DECIDE[Calibrated decision and abstention]
    CAL[Separate known/OOD calibration evidence] --> DECIDE
    DECIDE --> EVID[Typed evidence: what / where / why / limits]
    EVID --> UI[Playback, timeline, alternatives and review interface]
    EVID --> TEXT[Optional evidence-constrained language assistant]
    TEXT --> UI
    UI --> SELECT[Active review selection: uncertainty, novelty, diversity, coverage]
    POOL[Opt-in unlabelled learning pool] --> SELECT
    SELECT --> HUMAN[Human review: label / interval / Sa / feature / unsure]
    HUMAN --> STAGE[Reversible feedback staging; not trusted memory]
    STAGE --> AUTH{User authorises consolidation}
    AUTH -->|Yes| UPDATE[Update memory and small models, recalibrate, regression gate]
    UPDATE --> RELEASE[Publish version or rollback]
    RELEASE --> MODEL
    RELEASE --> RET
    RELEASE --> KNOW
    TEST[Sealed final evaluation roles] --> REPORT[Milestone-only evaluation of frozen release]
    RELEASE --> REPORT
```

Shared extraction does not grant a recording reference/training eligibility. Test observations may be stored in a protected evaluation namespace but cannot flow through the learning arrows. Calibration and supervised selection have explicit roles, separate from final testing. The boxes are capabilities, not separate server fleets or LLM agents.

## 1. Identity, supervision and role control

**Keep:** the coherent relative-symlink dataset view, stable asset/performance IDs, hashes, group-aware metadata, immutable manifests and protection overlays. Treat the current stage as historical; a future corrected registry/split snapshot must be separately versioned.

Add an annotation/evidence registry that distinguishes: supplied recording labels; user-supplied performance labels; manual timed phrase/section annotations; automatically derived pitch/tonic; expert-reviewed corrections; and model predictions. Preserve confidence provenance and scope. An automatic contour is not promoted to expert truth by renaming it an annotation.

Maintain three distinct stores: untrusted observations/feedback, approved learning/reference evidence, and protected evaluation/calibration evidence. A source/duplicate component cannot escape its protected role through a new filename, clip, stem or encoder. Approval is a role event, not a folder move. Contradictory labels trigger review, not automatic merging. Broad and narrow raag names remain different concepts unless an expert-approved relation says otherwise.

For **future** experiment design, audit feasibility of principal-performer-disjoint grouped development folds on classes that actually support them, and separately report an all-credited-musician stress test. Include duplicates/parents in both policies and disclose accompanist overlap under the principal-only policy. Do not silently relabel existing splits or open final tests to make folds. The current all-credited split has sparse known support and is unsuitable as the sole headline benchmark. HF remains a supplementary exploratory source until performer metadata is reviewed.

Use all role-eligible music where useful: even sparse classes can supply provisional references, while unsupported classes must not acquire a false “validated” status. Unlabelled learning-pool audio may support future representation diagnostics or unsupervised motif learning only under explicit experiment eligibility. Current protected material never becomes unlabelled training by dropping its label.

## 2. Timed audio and quality

Reuse streaming decode, arithmetic mono mean, continuous resampling, zero-start 30 s/15 s windows, validity masks and conservative peak attenuation for the pinned MERT branch. Preserve the pretrained frontend; do not import old CNN RMS settings or transpose MERT features to Sa. Originals remain read-only.

Maintain one sample-exact time map. Other estimators may need another sample rate; derive that stream with explicit alignment/versioning. Preserve original/stem correspondence if separation is tested. Start with original-mix pitch estimation; add vocal separation only if a controlled pilot demonstrates benefit, since it can distort ornaments or select the wrong source. Instrumental lead melody needs its own evidence route; a vocal-only estimator is not a universal instrumental solution.

Keep silence, insufficient duration, speech/no reliable melody, clipping/decoder issues, extractor disagreement and low concept fit distinguishable. Do not convert all poor observations to “unknown raag”. A quality detector itself requires testing; initially report explicit measured checks rather than claiming a validated all-purpose music/lead detector.

## 3. Two complementary perception streams

### Learned acoustic stream

Retain pinned MERT-v2-30s as the initial frozen backbone; its numerical interface and real hardware behaviour are already verified. Current cache: 4,096D summary, 30 x 2,048 one-second trajectory and two 750 x 1,024 token layers for a full valid 30 s input. L4/L24 are selected blocks, not guaranteed tonal/contextual interpreters.

MERT is a candidate feature source, not the identity of the product. Raw summary cosine performed poorly. Test a regularised linear probe and selected-layer/mean-vs-std ablations on approved cached development data before paying for another full encoder extraction. Any centring, scaling, PCA, learned projection or adapter is fitted on training groups only, saved with its own hash, and applied identically to references and queries. Changing the representation invalidates dependent indexes/calibration, even if the base cache remains reusable.

### Musical stream

Produce a fine-resolution predominant-pitch track with timestamps, voiced/unvoiced status and estimator scores. Pilot [RMVPE](https://www.isca-archive.org/interspeech_2023/wei23b_interspeech.html) as a pretrained vocal-pitch candidate against [PredominantPitchMelodia](https://essentia.upf.edu/reference/std_PredominantPitchMelodia.html) as an existing polyphonic-melody baseline. These are candidates, not chosen winners for this corpus. Pin code/weight revisions and verify model availability/licences during implementation. No new weights are downloaded by this design task.

Estimate Sa using original audio and a broad, configurable vocal/instrument range. [TonicIndianArtMusic](https://essentia.upf.edu/reference/std_TonicIndianArtMusic.html) is a baseline, not the final authority. Its public output is one tonic estimate, not a calibrated posterior or a built-in ranked candidate list. A wrapper can collect multiple long-context observations, group stable candidates and retain octave alternatives; this added reliability calculation must be tested independently.

Use one recording tuning hypothesis where supported; flag evidence of changes and permit validated section-specific tuning later. Do not independently retune every 30 s window or every phrase to make a candidate raag fit. Preserve each hypothesis, agreement evidence, uncertainty and octave relationship; use null calibrated confidence until calibration exists.

For a reliable pitch f(t) and tuning candidate s_j, retain c_j(t)=1200 log2(f(t)/s_j). Keep absolute frequency, full cents/register, pitch-class view, gaps and confidence separately. Unvoiced is missing, not Sa. Avoid hard semitone quantisation that erases ornaments. Align low-rate encoder trajectories to fine pitch evidence without pretending one-second averaging preserves every ornament. MERT token timestamps do not imply strictly local causal attribution because the encoder has contextual receptive fields.

## 4. Musical evidence and phrase memory

First implement descriptive measurements: pitch occupancy, register, stable-pitch dwell, movement direction, interval/contour shape, gaps and repeated fragments. Keep extraction parameters and valid coverage. Do not name a long-held pitch “nyas” or a contour “andolan” without a defined and validated detector/annotation contract.

Build a reviewed passage library from permitted manual phrase annotations. Store start, duration, raw transcription, source flag, label scope, performance ID, artist identity where supported and verification status. Resolve the audited undocumented/fractional flags and malformed/timing rows without changing raw files. Flag 2 offers raag-representative candidates; it does not make a phrase uniquely distinguishing from every allied raag. Unannotated passages are not negative phrase examples.

Use constrained dynamic time warping on reliable tonic-relative contours as an interpretable first matching baseline, with duration/stretch/gap limits, register-aware and pitch-class views kept separate. Compare against wrong-raag phrases, shared phrases and nonmatching segments. A generic descent or a good DTW score is insufficient for a pakad claim. Add a learned phrase embedding only after the baseline and labelled positives/negatives justify it.

The knowledge library has explicit sources, scope, traditions/variants, shared features and distinguishing claims. Start with the phrases/features we can verify; do not generate canonical raag rules from an LLM. Conflicting musical descriptions remain versioned review items. Phrase resemblance on a supplied unknown song can be useful even when the classifier abstains.

## 5. Actual task learning and concept memory

The system needs **learned raag discrimination**, not only nearest neighbours. Train small models on approved evidence with frozen perception initially:

1. A regularised linear classifier on cached summaries establishes whether task supervision improves over cosine retrieval.
2. Separate musical-feature and acoustic models establish each branch's contribution and failure conditions.
3. A small fusion/sequence head is added only if cross-group validation supports it. Include quality/missingness masks; pitch failure must not invalidate valid acoustic evidence or be disguised as a musical contradiction.

Choose examples/weights at class, duplicate-linked parent and recording levels so a long performance or many HF excerpts cannot dominate. Whole-recording labels are weak supervision for individual windows. Begin with a transparent recording-balanced weak-label baseline, then compare multiple-instance pooling over chronological bags; do not call every 30 s interval a verified positive phrase. Missing phrase labels do not become negatives.

Keep an episodic library of approved passages and a concept record containing multiple representative performances, small-space prototypes/distributions, uncertainty/support, known label relations and model version. A prototype from one performance is a provisional example, not a learned general raag distribution. Full 4,096D covariance is unjustified at current independent sample counts; start with regularised low-dimensional/distance models. Dynamic class addition can first add approved exemplars, but classifier dimensions, score calibration and validation support must be reconsidered before promoting that class.

If a supervised metric projection is useful, fit it on training data and rebuild the reference index in that saved space. Preserve exact search until scale actually requires approximate retrieval. Retrieved similar passages are supporting examples, not independent confirmation of a classifier built from the same features/data. Store branch scores separately; learn fusion from group-disjoint development predictions only when support permits, otherwise report disagreement rather than invent confidence.

## 6. Temporal reasoning on real musical time

Resolve overlapping windows onto one real timeline: at time t, average the valid local score contributions covering t using predeclared quality/coverage weights, then retain coverage. Never count 30 s/15 s overlaps as independent observations or label windows as 1 s musical proof.

First compare static predictions with a duration-aware sequence decoder that penalises unsupported rapid switches and includes ambiguous/unmatched states. For local scores l_t and state path y, an initial objective is sum_t l_t(y_t) minus a predeclared transition/duration cost. This is a decoding score, not automatically a generative likelihood.

If data supports learning ordered musical development, compare a small shared latent-state HMM or compact temporal convolution model with static/shuffled-order controls. Learn only from genuinely ordered recordings. Do not concatenate separate HF excerpts by chunk index; absolute offsets are unknown. Do not immediately fit a large per-raag generative “world model” to singleton classes. Temporal improvement must survive cross-performance evaluation; smoothing alone does not demonstrate learned grammar.

Boundary/mixture labels are needed to validate real film-song changes. Synthetic concatenations test time alignment and decoder plumbing, not authentic mixed-raag understanding. Threshold jitter is not evidence of modulation. Whole-song output reports supported intervals and unresolved duration, not just an average that hides an unknown majority.

## 7. Calibration and open-world decisions

Keep these axes separate: input/extraction quality, tuning reliability, concept support, candidate fit, ambiguity and temporal consistency. Weak tonal evidence is not automatically an unknown raag; poor audio is a different reason to abstain.

Calibrate supported known decisions on held-out known performances and rejection on separately designated OOD/domain examples. Select models on development evidence; fit final calibrators on independent calibration evidence where feasible. If this dataset cannot support both, use clearly labelled grouped out-of-fold development estimates and collect more independent data; do not assert formal coverage from correlated windows or adaptively reused validation.

Temperature scaling is a simple candidate for classifier score calibration, not an unknown detector by itself. [Calibration study](https://proceedings.mlr.press/v70/guo17a.html). Test distance-to-supported-concepts and branch disagreement as additional rejection evidence. Softmax always offers a class even for unfamiliar input; high softmax alone cannot prove known-raag membership. A calibrated result under one domain can still fail on Bollywood music.

Decisions carry reasons such as supported-known, ambiguous alternatives, unmatched-to-current-memory, insufficient-evidence, or insufficient-audio. Mixed/local-resemblance descriptors require the corresponding validated evidence. Before calibration, output comparative scores and explicit unvalidated status, not invented probabilities. Avoid unconditional promises of unknown rejection from 20 known-raag files.

Current Durga/Deshkar OOD-validation roles and Charukeshi/DarbariKanada final-OOD roles remain protected as defined; this design does not authorise extracting them. Add speech/nonmusic, instrumental, Western/other music and real film-song sets under new reviewed roles. A new test set must be screened against learning/reference groups. Unknown pretraining-corpus overlap cannot be certified from downstream source audits.

## 8. Evidence interface and language layer

Every output claim is typed: observation versus matched reference versus learned hypothesis versus musical interpretation. Include input/reference intervals, source IDs, estimator/model/feature versions, measured values, valid coverage, reliability, supporting and conflicting observations and the relevant reviewed knowledge item. Missing detection is not negative musical evidence unless the detector's recall supports that interpretation.

A conceptual response includes: analysis/model versions; audio quality; concept-support scope; tuning hypotheses; interval hypotheses/abstentions; measured features; matched passages; conflicts; and unresolved duration. Calibrated confidence is null until a matching calibrator exists. A film-song result may say “local resemblance to X at this interval; whole-song identity unsupported” while retaining measured pitch features.

The local interface shows/playbacks the input and reference passages, pitch/tuning uncertainty, timeline and alternatives. Optional LLM tools can read this evidence/curated knowledge and propose review actions. They cannot read raw audio as a classifier, alter scores, promote a concept or commit a learning update. Validate evidence IDs and schema before rendering a named claim. Template-only explanations remain available. Do not implement a graph database, vector service or multi-agent fleet merely for architecture terminology; local manifests/NPZ plus SQLite for transactional feedback are sufficient initially.

## 9. Active learning and authorised consolidation

Inference, learning-pool admission and model update are different actions. The learning switch controls whether new user-supplied observations may enter an opt-in review pool. Existing protected evaluation groups are ineligible for that pool regardless of the switch. Predictions do not become labels.

Prioritise review using uncertainty/disagreement, novelty, extraction reliability, diversity and gaps in independent class/artist support. Cap requests per parent recording and avoid asking the same overlapping passage repeatedly. Distinguish “help identify the raag” from “help correct the melody/Sa” when extraction is poor. An uncertain but unusable recording is not automatically the most valuable musical annotation. Diversity-based acquisition is a tested research direction; its benefit here must be measured rather than assumed. [Core-set active learning](https://arxiv.org/abs/1708.00489).

Human responses can label an interval, confirm/correct Sa, identify a feature, mark mixed/unfamiliar material, or say unsure. Keep reviewer provenance and conflicting feedback. A user-supplied label is evidence with provenance, not automatic expert verification. Repeated uncertain samples may form a provisional review cluster but must not automatically create a named raag class.

Consolidation after explicit user authorisation:

1. Validate feedback, musical/identity conflicts and protected-role/duplicate exclusions.
2. Add accepted episodes to a candidate memory version; retrain small heads/prototypes if applicable. Base encoder stays frozen initially.
3. Recalibrate dependent decisions; a new class or representation invalidates old confidence mappings.
4. Run development regression and retention tests with replay of old approved training examples. The regression bank is repeatedly inspected development evidence, not a pristine final test.
5. Publish the whole compatible model/memory/transform/calibrator/schema bundle atomically or retain the previous release. Allow rollback and provenance-aware withdrawal of erroneous feedback.

Sealed final sets are run only at planned milestones; repeated inspection would turn them into development data. Test results never trigger an automatic training update. Encoder adaptation is a later isolated experiment requiring a new extraction namespace and full downstream revalidation, not the default response to every correction.

## 10. What is learned, and why this is an AI system

| Component | Learning | Update trigger |
|---|---|---|
| Registry, timing, permissions | Deterministic | Versioned metadata/role review |
| Music and pitch perception | Pretrained/frozen initially | Explicit validated replacement/adaptation experiment |
| Raag discrimination and metric space | Small supervised models | Approved training snapshots/consolidation |
| Phrase/prototype memory | Reviewed examples; optional later learned matching | Accepted annotated evidence |
| Temporal model | Small learned model only after a supported baseline | Ordered training evidence and validated benefit |
| Calibration | Fitted correctness/rejection mapping | Matching model/memory version and designated calibration data |
| Acquisition | Initially explicit scoring/diversity policy | Label-efficiency experiments, not reward-driven self-modification |
| Language layer | Optional pretrained model | Evidence schema and deployment needs |

The defining capability is the closed loop of perception, learned concepts, evidence-based decisions, targeted review and controlled updates—not a claim that “ML” and “AI” are different mechanisms. An LLM does not turn a weak acoustic classifier into musical understanding. Active learning does not require reinforcement learning, unrestricted autonomous agents or online modification of the encoder.

## 11. Execution shape and evaluation gates

Start as an offline local-file analyser; no real-time latency promise follows from a 30-second bidirectional encoder or recording-level tuning analysis. For arbitrarily long files, use bounded waveform buffers and recording-level accumulated tuning evidence, not a silently truncated whole-file array. Preserve timestamps across every processing rate.

Use the current .venv and RTX 4070. Reuse frozen cached MERT outputs. Run heavyweight extractors sequentially when VRAM budgets require it; measured extraction used about 2.8 GiB reported VRAM. Do not assume a second model can coexist without a benchmark. CPU handles decoding, phrase matching, exact retrieval and small-model alternatives; keep bounded queues and disk quotas. With about 80 GiB free, do not cache every augmentation or separator output. New features live in new versioned artifact namespaces. No extra service or dependency is required just to write this plan.

A gate that fails is a useful negative result, not permission to add complexity or expose tests.

| Gate | Evidence required |
|---|---|
| Annotation import | Start/duration semantics tested, flags preserved, malformed/out-of-bounds rows staged, no held-out leakage |
| Pitch/Sa pilot | Independently reviewed development excerpts; voicing precision/recall, pitch accuracy, cents and octave errors, missing-output coverage; instrumental limitations reported |
| Learned concepts | Recording/parent-level macro-F1, top-k, baselines, class/artist support; linear versus acoustic-only versus musical-only versus combined ablations |
| Phrase evidence | Independent positive/shared/negative examples, timing precision, matching false positives and named-claim faithfulness |
| Temporal reasoning | Static versus ordered versus shuffled controls; duration-aware boundary/segment evaluation on appropriately annotated data |
| Open set | Known coverage/risk, false-known rate, withheld-raag/domain performance, calibration and file/group uncertainty |
| Active learning | Improvement versus equal-budget random review, independent-parent diversity, accuracy per annotation minute |
| Consolidation | New-concept performance, retained old-class performance, calibration/latency changes, rollback/provenance checks |
| Film songs | Expert-marked local resemblance/mixtures and unsupported intervals; no compulsory whole-song label |

## 12. Build order and immediate deliverable

1. **Musical-evidence foundation:** annotation import/review manifest, independent small pitch/Sa development reference, and a bounded two-estimator pilot. Define the typed evidence contract now, alongside timings/masks. Do not bulk-extract a new melody cache before this pilot passes.
2. **Train the smallest task-specific baseline:** a recording-balanced linear head on already cached features, alongside simple musical features when available. This is an experiment, not a new full CNN or backbone. Its results determine whether to add a small metric/fusion head.
3. **Reviewed phrase memory:** provenance-backed annotation import, interpretable contour matching and reference playback, with shared-feature controls. Add expert knowledge incrementally rather than claiming all 61 raags are explained.
4. **Local and temporal decisions:** fuse only supported evidence, resolve overlap, compare static/temporal models and annotate development boundaries.
5. **Calibrated open-world output:** known/OOD/domain calibration, uncertainty/coverage reporting and evidence-only explanations.
6. **Review interface and learning loop:** acquisition, staged feedback, authorised versioned consolidation, replay/regression and rollback. A minimal annotation interface can appear during step 1; automatic updates wait for these gates.
7. **Milestone external assessment:** new independent raw audio, local musical annotations where possible, protected untouched final sets. Reassess claims as data grows.

The immediate implementation is therefore **annotation quality + trustworthy raw-audio melody/Sa + evidence records**, with a cheap supervised cached-feature control experiment next. It is not another unsupervised retrieval sweep, a mandatory LLM, a large “world model”, or a silent rewrite of the existing datasets. The target remains an open, user-directed learning system, with capability claims earned block by block.

## Decisions relative to the older PDF

Keep frozen music perception, parallel melody, episodic/concept memory, evidence-constrained language and guarded consolidation. Strengthen the design with verified annotation provenance, support-aware classes, actual supervised discrimination, explicit observation/reference/test separation, partial-evidence outputs and independently validated tuning/pitch. Defer per-raag world models, automatic unknown-cluster promotion and augmentation-reliability scoring until evidence supports them. The PDF's all-unlabelled representation-learning phase must never include protected evaluation material. No trained or perceptual capability is established by this architecture document alone.
