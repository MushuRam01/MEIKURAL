# AI-native MEIKURAL: block plan and decisions

Status, updated 29 November 2026: an end-to-end experimental application is implemented; see [run 17](17_system_implementation.md) and [the application guide](../README.md). Historical foundation status: full protected retrieval has run and remains weak. **The current proposed target is [architecture 16](16_target_ai_architecture.md), grounded in [audit 15](15_architecture_readiness_audit.md).** The bootstrap plan below is retained as historical context; its pending-execution statements are not the current run status. Existing source/cache/experiment identities are unchanged by the redesign. Historical CNN code remains under `STFT_trial/`.

## 1. Requirements traceability

| Requirement | Planned owner | Evidence / acceptance | Current state |
|---|---|---|---|
| Reference raw audio without duplication or mutation | dataset registry | checksums, stable source inventory | audit complete |
| Canonical provenance and missing metadata review | `data/registry`, SQLite migrations | no invented identities or labels | asset inventory complete; canonical performance registry pending |
| Duplicate and artist leakage control before chunks | `data/splits` | hard-fail duplicate/artist crossings | versioned primary/combined stage splits implemented; sparse/unknown-artist limits recorded |
| Frozen pretrained music encoder | `encoders/mert.py` | pinned weights/code, actual tensor assertions, no trainable parameters | initial adapter and GPU/CPU smoke complete |
| Valid timing, masks, feature fingerprints | `audio`, `features` | padding invariance, resumable atomic cache | sample-exact index and resumable cache implemented; bulk features pending |
| Parallel melody and tonic reliability | `audio/melody` | raw-audio estimator diagnostics; annotations optional | planned |
| Exact retrieval baseline | `retrieval`, episodic memory | exclude query/test data, cross-artist retrieval report | exact baseline implemented/smoke-tested; full report pending |
| Distribution-based raag concepts | `concepts` | compare kNN/centroid/shrinkage methods on validation | planned |
| Ordered temporal reasoning | `temporal` | HMM first, compare static vs ordered/shuffled sequences | planned |
| Calibrated unknown/ambiguous decisions | `openset` | withheld-raag tests, coverage-risk and false-known rate | planned |
| Structured evidence and optional local LLM | `inference`, `agent` | explanation cannot alter acoustic scores | planned |
| User-controlled active learning | `feedback/acquisition` | diverse representative review queries; unsure allowed | planned |
| Controlled continual learning | `feedback/consolidation` | explicit authorisation, replay, versioning, rollback | planned |
| External evaluation and provenance | `evaluation` | recording-level metrics, uncertainty, protected roles | planned |

## 2. Repository plan

```text
AI_system/
  architechture/                 # findings, plans, decisions, verification
    inventory/                  # small coverage/review reports
  audit_misc_tmp_scripts/        # re-runnable audits, setup and bounded probes
  configs/                      # versioned settings; no credentials
  src/ragsense/
    encoders/mert.py             # initial frozen adapter
    data/ audio/ features/       # subsequent blocks, not implemented yet
    retrieval/ concepts/ temporal/ openset/
    inference/ agent/ feedback/ evaluation/ api/ ui/
  tests/
  docs/                         # implementation/deployment docs after block finalisation
  artifacts/                    # ignored outputs, model snapshot, local inventories
```

Only implemented folders exist. Raw corpus remains at root `data/raw/...`; future YouTube/other-dataset inputs will be separate referenced sources. Do not copy data into `AI_system`. Root `.venv` is reused, preserving CUDA Torch. Root `.ruff_cache` is a lint cache. Record autonomous decisions in root `agent_log.md`.

## 3. Unresolved assumptions and explicit defaults

- Inventory all 61 supplied raag identities; do not inherit the CNN's seven-class selection. A future experiment can select a supported subset through configuration.
- No guessed ground truth from filenames. Preserve Saraga JSON UUIDs and names. Numeric confidence remains null until its meaning is defined; metadata provenance is recorded instead of invented certainty.
- Principal-artist candidates need review: 46 lead flags are missing. Grouping all credited musicians is more stringent and produces a 75-recording connected component. Do not describe vocalist-disjoint testing as disjoint across all musicians.
- Forty raags have one labelled recording; a complete 61-way independent known-raag test is unavailable from this corpus. Prefer artist-grouped folds on supported classes, and explicitly mark singleton exploration. Do not force 70/15/15 coverage.
- OOD calibration raags and final OOD test raags must be distinct and predeclared. No identities selected yet. Future external material may change feasible evaluation coverage.
- External uploads must have an explicit role: evaluation-only, unlabelled learning pool, or approved learning evidence. If an evaluated example becomes learning data, preserve the earlier result, record the role transition, and exclude it from later independent test claims.
- Working proposal: 30-second windows, 15-second stride, starts at 0, retain right-padded final windows with masks. This differs from negative-start STFT trials and matches the checkpoint's valid-prefix mask contract. Exact sample indexing belongs in the next block.
- Sa is recording-level melody evidence; poor tonic confidence reduces that branch, not the encoder's validity. Existing pitch/tonic annotations cannot be inference dependencies.
- The target model is pinned MERT-v2-30s, not a silently substituted older MERT. Early block L4 and final block L24 are the initial pair. PDF L23 vs final-layer terminology is reconciled explicitly in the encoder plan; layer ablations remain required.
- Model weights are CC BY-NC 4.0. Corpus redistribution permissions are not established by local metadata. Do not commit audio or checkpoint downloads.
- No automatic training or consolidation simply because the application receives new audio. The user controls whether learning is enabled and when staged evidence may be consolidated.

## 4. Phased implementation and acceptance

1. **Registry finalisation and split proposals.** Convert reviewed identities into canonical recording/performance IDs, distinguish file assets from performances, add SQLite version history and role events. Review artist/alias issues and duplicate candidates. Generate group-aware folds and leakage reports. Gate: every supervised example has provenance; no claimed split with unreviewed grouping gaps.
2. **Chunk index and feature store.** Build sample-exact windows/masks after split assignment. Integrate the frozen adapter with bounded decoding, content-addressed atomic writes, resume markers, disk budgets, source/config/model/code hashes. Cache selected token layers, one-second sequences, summaries and timing. Gate: padded/unpadded equivalence, deterministic tolerance, interruption recovery, shape and quota checks.
3. **Retrieval baseline.** Exact cosine search over eligible learning episodes; never query/test episodes in the reference index. Compare centroid, kNN and small regularised probes. Report artist diversity and recording-level uncertainty. Gate: measured performance against random/majority baselines; no promised outcome.
4. **Melody integration.** Estimate pitch and recording tonic from audio, validate against annotations on designated development examples, retain voicing/confidence/octave evidence. Gate: missing melody does not invalidate embeddings; ablate its contribution.
5. **Concept and temporal inference.** Evaluate prototype distributions, then HMM on reduced/clustered trajectories. Resolve overlapping windows onto a single recording timeline; never count overlaps as independent evidence. Gate: static-vs-temporal and shuffled-order diagnostics on predeclared cases; negative results remain valid findings.
6. **Open-set and mixtures.** Calibrate on validation only; evaluate untouched known/OOD/domain/transition sets separately. Gate: measured coverage-risk, false-known rate, calibration and timeline metrics.
7. **Local evidence interface and optional agent.** Typed evidence, reference playback, read-only tools, locally served explanations. Gate: no invented musical facts or acoustic score changes; safe metadata handling.
8. **Active and continual learning.** Select diverse uncertain/novel/disagreeing recording intervals; collect labels, confidence, expertise and unsure; stage reversible events. User-authorised updates modify memory/small models first, then replay/regression checks and version publication or rollback. Encoder adaptation is a later isolated experiment with its own feature namespace.

## 5. Risk register

| Risk | Consequence | Control / experiment |
|---|---|---|
| Few independent examples per raag | optimistic chunk metrics or absent known-test support | recording-level reporting, grouped folds, external coverage, support counts |
| Performer/timbre dominates embeddings | same-singer retrieval mistaken for raag understanding | cross-artist evaluation, retrieved-artist diversity, layer/melody ablations |
| Artist metadata gaps | leakage through incorrect grouping | preserve all credits; review vocalist/album candidates; name split policy precisely |
| Duplicate screen misses excerpts/alternate versions | inflated external results | exact hashes plus fingerprints, future subclip alignment and manual review |
| Tonic octave errors and weak melody | misleading pitch evidence | retain candidates/register/confidence; downweight melody; diagnostic annotations |
| Limited disk capacity | incomplete or corrupt extraction | about 32 GB selected tokens estimated; disk budgets, atomic writes, no all-layer cache |
| Unknown examples reused for tuning | biased rejection metrics | separate OOD validation and final OOD evaluation with immutable manifests |
| Self-training on incorrect outputs | reinforcing mistakes | no prediction-as-label default; staged verified feedback and explicit consolidation |
| Encoder revisions or precision change features | incompatible caches and memories | pinned snapshot/source hashes, config/code/environment versions, namespace separation |
| Fluent explanations exceed evidence | unsupported musical claims | typed references, no-LLM mode, faithfulness tests |

The user authorised this bounded audit and encoder setup. No acceptance of future experiment choices, split identities, or full training is inferred from it.
