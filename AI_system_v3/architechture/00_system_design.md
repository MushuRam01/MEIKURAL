# End to end system design

## Objective and boundaries

V3 should generalise within learned raags, analyse temporal musical evidence, recognise inadequate support, discover recurring unfamiliar patterns and learn reviewed concepts. Its initial domain is Hindustani classical vocal and instrumental performances. Film songs, mixtures and cross-tradition recordings are separate evaluation strata; the system can return unresolved structure or candidates without claiming verified identities.

“Unseen” has three meanings: a new performance of a trained concept; a concept without acoustic training examples but with reviewed knowledge; and a concept absent from both available examples and knowledge. Their outputs are respectively trained recognition, knowledge-assisted hypothesis and provisional unfamiliar group. These are separately scored. An unfamiliar timbre, wrong Sa, noise or accompaniment dominance must not automatically create a new raag.

![System](../diagrams/01_system.svg)

## Component responsibilities

| Component | Input and output | Authority |
|---|---|---|
| Source registry and role resolver | Source audio, metadata, hashes, parent/artist links → immutable eligibility snapshot | Determines fitting, memory, discovery and evaluation permissions |
| Audio and quality pipeline | Raw mix → aligned masked streams and quality observations | Detects decode failure, missing evidence and invalid timing |
| Musical perception | Acoustic frames, melody/Sa hypotheses, rhythm → contextual embeddings, phrase boundaries, sections, roles | Produces measured estimates, with task-specific validation status |
| Concept scorer | Phrase/performance embeddings → known-class ranking, distances and disagreement | Supplies acoustic hypotheses, not semantic truth |
| Decision policy | Calibrated scores, support, quality, novelty → typed decision state | Sole authority for accepted acoustic identity |
| Evidence service | Hypotheses and permitted memories → supporting/contradictory timed passages | Enforces role, provenance, source-group and model-version filters |
| LLM coordinator | Evidence bundles, reviewed theory, user request → bounded read-only tool calls and cited explanation | Cannot change acoustic acceptance, eligibility, labels or model weights |
| Review and learning service | Explicit human decisions and eligible observations → candidate release | Requires consolidation authorisation and release checks |
| Studio UI | Timeline, candidates, playback, evidence and review | Clearly separates estimates, reviewed facts and provisional concepts |

## Inference from upload to answer

1. Store the upload under a generated ID, stream its content hash, decode safely and resolve source/parent/protection identity. Filename/folder labels and artist names are unavailable to prediction. Prediction is allowed for protected audio, but persistence remains evaluation-scoped and nonlearning.
2. Read a continuous arithmetic channel mean. Preserve exact sample count and absolute timestamps. Derive encoder, melody and rhythm streams from this clock; carry validity and overlap masks. No interpolation across unrelated HF excerpts.
3. Run a cheap full-duration pass for quality, melody/Sa proposals, acoustic embeddings and activity/structure. Work is bounded by context windows and cached by content plus protocol. All identity summaries use the same predeclared time-coverage policy during training, calibration and service inference.
4. Encode local trajectories and aggregate phrases in chronological order. Retain source quality and alternative Sa hypotheses. Section and role predictions provide evidence selection, not a shortcut raag label from taal or form.
5. Produce three-seed ensemble rankings and embedding distances. Class/recording support, quality, novelty and calibrated prediction sets determine whether the output is supported, ambiguous, unfamiliar or inadequate. Do not pool several correlated measurements as independent votes.
6. Retrieve distinct-parent permitted examples and reviewed phrase/theory records for leading and competing hypotheses. Return positive and negative evidence with timestamps. Similarity is a comparative quantity; a neighbour is not proof of a named pakad.
7. Send a compact immutable evidence packet to the LLM. It may request targeted high-resolution analysis or competing examples through an allowlisted tool. The decision engine is rerun deterministically after any added evidence; the LLM cannot override it. The final adaptive analysis policy itself is frozen and calibrated.
8. Validate the explanation's IDs, spans, numeric values and claim types. Invalid output gets one repair attempt then a deterministic numerical report. Save the analysis, evidence references and tool trace under the release identity.
9. Ask for review only when useful. Explicit opt-in stores a new eligible observation in discovery/review memory. Explicit consolidation, never a conversation implication, is required for model updates.

## Musical hierarchy

Frames support pitch/voicing/onset observations. Phrases describe melodic movement across seconds. Sections describe longer development. Performance-level analysis integrates phrases and contradictions, retaining unresolved transitions. Different semantic axes can overlap:

- Section/form: alap, jor, jhala, bandish, gat and reviewed other labels.
- Roles/activity: lead voice, lead instrument, tabla/percussion, drone, repeated melodic accompaniment, free-rhythm exposition, rapid melodic elaboration and speech/noise.
- Rhythm: pulse, metric tempo, rhythmic density, beat/sam and supported taal hypotheses.
- Raag: familiar identity candidates, ambiguity, an unfamiliar group or insufficient evidence.

Named lehra requires evidence of repeated melodic accompaniment in context. Generic repetition alone supports only a repetition observation. Theka requires a relevant percussion pattern and rhythmic context, not simply “tabla present.” Absent labels stay masked during supervised fitting. [Format-dependent structural research](https://www.ee.iitb.ac.in/course/~daplab/publications/2016/tpv_ss_kg_pr_ISMIR_2016.pdf).

## Memory and learning separation

Four stores are distinct: trained concept references, reviewed musical knowledge, eligible unresolved observations, and protected evaluation analyses. They share a registry and access checks, not a unioned search index. Raw evaluation audio, annotation labels, features, embeddings, summaries and LLM transcripts cannot enter trained or discovery memory through an indirect route. Knowledge-only raag descriptions are tagged by experiment role; leave-concept-out acoustic experiments suppress identity-specific descriptions when claiming a truly unknown concept.

Persistent conversation memory can remember a user's display preference. It cannot turn a user assertion into a reviewed musical fact. Observation grouping, naming, reference admission and weight fitting each have their own reversible events.

## Phrase comparisons

Retrieve contextual embedding neighbours first, then optionally compare usable contours with the existing constrained-DTW utility under a new V3 evidence protocol. Compare absolute/tonic-relative register and octave-folded contours separately; retain valid gaps and duration/warping coverage. Use reviewed phrase identities and distinct-parent references where available. Until independently validated, matching costs remain comparative diagnostics. A missing template match is not proof that a characteristic phrase is absent from the performance, and a low cost does not by itself establish a named pakad. Competing-candidate evidence can report differing learned support without inventing a musicological contradiction.

## Evidence contract

Each claim includes its type (`measured`, `model_estimate`, `reviewed_annotation`, `theory_statement`, or `hypothesis`), source, time span, protocol/release, support quality and limitations. “Pitch rises by X cents” is a measurement. “This is a pakad” requires a reviewed annotation or independently validated detector. LLM fluency cannot increase confidence. A human-reviewed label can be stored even if acoustic evidence is poor; that does not make the recording suitable for fitting.

The complete graph is implemented initially as typed rows/edges in SQLite plus JSON exports and exact vector search. A graph database, multi-agent framework and distributed vector service are unnecessary for the current corpus. Scale them only after profiling.

## Product surfaces

The Studio has Analyse, Evidence timeline, Unknown groups, Review, Learning releases and Evaluation views. Playback seeks to claim timestamps. It shows candidates separately from accepted identity, reviewable sections with overlap, source-estimate uncertainty and a clear “insufficient evidence” path. Users can ask why two candidates differ, request another passage, correct a boundary or group, and inspect/undo an authorised learning release. Review labels are hidden in prediction and shown only in authorised evaluation/review views.

See [model specification](01_perception_models.md), [LLM protocol](04_llm_and_evidence.md) and [runtime contracts](06_runtime_interfaces.md).
