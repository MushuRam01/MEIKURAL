# Data and supervision plan

## Local starting point

The canonical corpus view is `data/AI_sys/manifest.jsonl` plus `_dataset.json`. It points to raw originals through relative symlinks. Never combine that view with raw directory enumeration as additional examples. Corrections and role overlays are separate versioned artifacts.

The earlier [readiness audit](../../AI_system/architechture/15_architecture_readiness_audit.md) measured 108 Saraga Hindustani recordings, approximately 43.56 hours and 61 labelled concepts across 93 labelled recordings; 40 concepts had one recording. Existing HF data has 1,960 excerpts, 412 parent IDs and unresolved artists. These are inherited inventory findings, not a fresh audio audit. V2's corrected development set has 1,802 assets, 61 training classes and 332/28/29/21 train/selection/known-calibration/OOD-calibration groups. Eleven training classes have one parent group. Group counts are not verified independent performer counts.

Saraga supplies manual phrase and section material, but its pitch and tonic files are automatic derivatives. Published phrase columns are start, flag, duration, notes. Local unknown/fractional flags, malformed rows and timing issues must remain reviewable. In the approved source-training scan, 38 phrase files yielded 2,369 structurally valid rows; 42 section files were available. These are not all independently reviewed gold. [Saraga organisation](https://mtg.github.io/saraga/organization.html).

## Additional sources and admission decisions

| Source | Intended contribution | Current design decision |
|---|---|---|
| Existing Saraga Hindustani | Core identities, melody phrases, performance sections, sam | Primary source; inherit protection and use eligible roles only |
| Existing pinned HF excerpt source | Extra labelled acoustic diversity | Exploratory profile; parent grouping and unknown-artist limitation retained |
| [CompMusic raag dataset](https://compmusic.upf.edu/node/328) | More full performances and stable recording/raag IDs | High-priority access candidate, not available training data. [Audio record](https://zenodo.org/records/7278511) is restricted; API confirmed request-required copyrighted audio |
| [Hindustani Music Rhythm dataset](https://compmusic.upf.edu/hindustani-rhythm-dataset) | Taal-cycle supervision, beat/sam and tempo | Candidate auxiliary source; publication reports 151 excerpts/about five hours. Existing test-corpus purpose must be preserved or explicitly reclassified in a new experiment |
| [Tabla Solo dataset](https://compmusic.upf.edu/tabla-solo-dataset) | Percussion onsets, bol sequence and form evidence | Candidate auxiliary source; one principal performer/source, so it cannot establish performer generalisation |
| [Indian Music Tonic dataset](https://compmusic.upf.edu/datasets) | Independently annotated tonic diagnostics | Candidate reviewed pilot reference after role, access and overlap audit; not automatic tonic training input |
| Saraga Carnatic | Optional generic source-role/voicing/pulse transfer, including multitracks | Secondary phase only; retain tradition labels, audit overlap, never merge raag concepts across traditions |
| Newly commissioned/permissioned recordings | Independent artists, new concepts, sections, pitch/Sa and lehra | Preferred way to close supervision and evaluation gaps |

New sources are not downloaded during design. No contact/access request is sent. API metadata for DOI 7278510 resolves to version record 7278511, restricted audio with no accessible file list. A top-level licence field does not grant access to the underlying copyrighted recordings. Retain exact asset rights and access conditions before acquisition. [Official API](https://zenodo.org/api/records/7278510).

For every candidate, create a manifest with original source ID, version, checksum, MBID/parent, reviewed artist IDs, source split, licence/access evidence and label provenance. Group identical recordings, re-encodes, excerpts and known performers against all existing corpora and protected audio before assigning experiment roles. Overlap candidates create conservative connected groups pending adjudication. A source's “new dataset” status does not make its content independent.

No web titles, filenames, LLM answers or inferred performer names create gold labels. Alias merges require explicit approved mappings. Broad/compound concepts remain distinct. Missing metadata remains null.

## Roles before windows

![Governance](../diagrams/05_data_roles.svg)

`source_split`, `experiment_role`, `task_permissions` and `protection_group` are distinct fields. A single protection component can contain many assets and must stay within one role. Roles apply to all derivatives, including encoder adaptation, augmentation, pseudo-labeling, teacher distillation, theory retrieval, discovery and LLM training traces.

| Role | Fit scaler/encoder/head | Reference/discovery memory | Permitted use |
|---|---|---|---|
| `fit` | Yes | Training references; discovery only under its explicit subprotocol | Supervised and self-supervised learning |
| `selection` | No | No | Models, hyperparameters, tool policy, acquisition-policy comparison |
| `calibration_fit` | No | No | Temperature and prediction-set residuals after model/policy freeze |
| `policy_validation` | No | No | Select novelty/acceptance/quality cutoffs; do not fit representations |
| `release_audit` | No | No | Independent frozen-policy estimates; no threshold/model selection |
| `development_unknown` | No in that episode | No across its scoring boundary | Unknown/novelty development scoring; identities excluded from fit |
| `protected_final` / original OOD finals | No | No | Remain sealed until separately authorised final protocol |
| `external_development` | No | No | Historical handpicked reports and descriptive evaluation only |
| `eligible_unresolved` | No until consolidation | Opt-in provisional discovery only | Review and unknown grouping; model version fixed |
| `quarantine` | No | No | Metadata/integrity/overlap adjudication |

No existing selection or calibration material is automatically promoted to fit. Seed V3 from the corrected allowed development roles and create a new overlay. A proposed split of the 29 existing calibration groups could only make calibration support smaller; do not manufacture a production benchmark by arbitrary ratios. Allocate sufficient new independent data to calibration_fit, policy_validation and release_audit. Until available, use development-only decisions with explicit sparse support. Split assignment is a deterministic constrained group allocation, with a frozen seed and a feasibility report, not fixed percentages that silently fail rare classes.

Maintain strict Saraga artist-reviewed and exploratory combined profiles. Principal plus expanded credited musician grouping is the conservative default; report principal-only sensitivity separately. Unknown artists remain unresolved. The existing strict primary evaluation is sparse and cannot be advertised as a broad independent test.

Open-world development episodes use only originally eligible learning-pool groups and concepts, assigned to separate support/query roles before fitting. Whole withheld identities must be absent from encoder adaptation and knowledge retrieval for a truly novel-identity claim. The reserved final identities Charukeshi and DarbariKanada never become development-unknown episodes. Existing Durga/Deshkar OOD-calibration groups cannot fit the acoustic model or become learning memory through novelty experiments. Episode manifests prevent a group used in selection/meta-learning from later being called independent audit evidence.

## Annotation programme

Initial budgets below are acquisition targets, not available labels. Select by eligible parent/artist diversity and quality, without looking at protected final annotations.

| Task | Initial review budget | Annotation protocol |
|---|---|---|
| Sa | 60 development performances, multiple instruments/voices where feasible | Two trained reviewers, octave alternatives and disagreement; references independent of predicted Sa |
| Melody/voicing | 120 passages × 15 seconds = 30 minutes | Correct contour, gaps and lead source using listening/spectral inspection; retain uncertainty and reviewer provenance |
| Section/form | 30 complete performances, including instrumental and vocal | Independent boundary/label pass by two reviewers; adjudicate disagreements |
| Role/theka/lehra | 180 × 30-second passages = 90 minutes | Overlapping role spans, repetition links and rhythmic context; absence unknown unless explicitly annotated |
| Phrase/contrast | 300 phrase examples across supported concepts | Review boundaries, notes when possible, representative status and similar-raag contrasts |
| Fresh raag support | Aim for at least five distinct performances and three reviewed principal artists per supported concept | Acquisition target only; class may stay provisional if infeasible |

All reference pools need fit/select/audit separation at recording/artist-group level. These budgets do not guarantee sufficient per-class statistical confidence. Gold labels include provenance, reviewer expertise, disagreements and allowed tasks; a “manual” source flag alone is not a blanket quality guarantee. Silver predictions can supply consistency training only on fit data with confidence/missingness masks. Evaluate on independent human references. For repeated reviews of the same underlying source, do not count reviewers or passages as extra independent performances.

## Rights and artefacts

Saraga audio/annotations and the selected MuQ weights are noncommercial research resources; their source-code licences are distinct. Asset licence nulls remain null until supported by provenance. [Saraga licence](https://raw.githubusercontent.com/MTG/saraga/master/LICENSE.md), [MuQ weights](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter).

Keep originals in place and read-only. Store new derived features, model weights, uploads and feedback under ignored `AI_system_v3/artifacts/`; reference shared compatible caches by immutable paths and hashes. Do not create duplicate Parquet audio payloads for the existing HF source. Public audio redistribution or commercial service is outside the current research design.
