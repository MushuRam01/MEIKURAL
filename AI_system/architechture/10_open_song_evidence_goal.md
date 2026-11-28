# Open-song evidence goal — 2026-11-28

The user clarified that the target must handle raw Bollywood/other songs, explain local raag-related identifying features when supported, and preserve those observations even if the overall result is unknown. This is a target requirement, not an implemented inference capability.

## Architectural consequence

Keep acoustic similarity, explicit musical measurement, named feature interpretation and final raag decision as distinct evidence levels. Add a curated, provenance-backed musical-knowledge library and validated musical-feature/phrase comparisons to the planned melody/retrieval/temporal branches. Embeddings alone cannot produce justified pakad or other named-feature claims; the optional LLM must not fill that evidence gap.

Evidence should carry input/reference intervals, measured values, detector/matcher version, reliability, curated source/annotation IDs, and whether a feature is shared or distinguishing. A final unknown result may retain supported features and competing hypotheses; an insufficient-quality result may justify none. Absence of a detected pattern is not automatically a musical contradiction. Any output-contract extension needs schema design and tests when its block is implemented.

Film songs require time-local interpretation. Report local resemblance/influence separately from whole-song identity; evaluate mixed/transition outputs against suitable annotations. Recording-level Sa is an initial baseline: preserve absolute pitch and register, flag possible tuning changes and test segment-specific tonic handling before claiming modulation support. Retain fine-resolution melody for ornaments alongside one-second encoder trajectories. Do not treat independently supplied clip indices as continuous full recordings.

No new detector, melody estimator, calibrated status engine, model training or inference service was implemented by this explanation task. Existing frozen stage/source code was deliberately untouched to preserve code/cache identities. The explanatory artifact is `play_tmp/index.html` with a standalone SVG and companion README; scenario text is explicitly hypothetical.

## Verification

Headless Chrome desktop/mobile visual inspection and five scenario-button checks passed, with local-only page resources and no horizontal viewport overflow. This verifies the explainer, not the scientific claims it describes. Existing stage-test results are reported as recorded milestones, not rerun results.
