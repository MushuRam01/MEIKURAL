# MEIKURAL v2 — independent build

Authorised 29 November 2026: new end-to-end implementation, training, UI, presentation, final commit/push. The earlier experiments and raw files remain intact.

## Objective and evidence contract

Identify plausible Hindustani raag candidates from raw audio, show the passages and measured features behind them, recognise inadequate evidence, and request useful human feedback. Reliability is an empirical property measured on withheld recordings, not a property conferred by calling software “AI”. No promise of universal recognition or guaranteed accuracy. No LLM is acoustic ground truth; grounded numerical/textual explanations are preferable to an extra generative model that could hallucinate musical facts.

## Data and isolation

Import the completed corrected combined-development snapshot, never the folder union. It supplies 1,802 assets: 1,450 training, 136 selection, 113 calibration, 103 OOD calibration. Duplicate/parent roles: 332 / 28 / 29 / 21 respectively. Artist identities in HF remain unknown. Inherit the checksummed external-overlap quarantine and corrected artist overlay. Original final/OOD tests remain sealed. Handpicked external validation is only opened after control selection is frozen. The previously queried Bhimpalasi validation source stays protected.

## Model candidates fixed before new external results

1. Raw acoustic melody from Essentia Melodia; no supplied pitch/tonic as model inputs. Shared RMS/peak-limited gain and arithmetic channel-mean decode.
2. Recording-level Sa observations, consensus modulo octave. Pitch-class features are octave invariant. Consensus agreement is not an expert confidence estimate. No guessed tonic fallback.
3. Features: 60-bin pitch occupancy, four 12×12 time-delayed melody surfaces (0.25/0.5/1/2s), 49 movement bins, three directional 12-bin profiles and three quality measurements: 724 numbers per successful window.
4. Predeclared controls: pitch MLP, fusion MLP (724 + pinned 4,096-dimensional MERT), regularised pitch ridge. Parent/class/asset-balanced fitting. MLP 256→128→61, LayerNorm/GELU/dropout0.4, AdamW, 80 epochs; select group macro-recall, then accuracy, earliest epoch/control tie. CPU fallback; CUDA used for task-model fitting.
5. Selection temperature, separate calibration prediction sets, explicit class support, empirical abstention. Sparse calibration and domain shift are disclosed. An independently established precision bound is required before a reliable identity claim.
6. Explain feature ablations, pitch/movement plots and distinct-parent training passages. Measurements do not establish nyas, pakad, or a raag’s formal grammar.
7. Explicit versioned learning with staged review, duplicate/protection screen, replay of original training, unchanged internal controls, regression gates, atomic activation and rollback. No automatic learning from model guesses/evaluation labels. Uncertainty/diversity review queue prioritises eligible observations.

Bulk melody extraction is now authorised by the user's new end-to-end request. It is experimental acoustic feature generation, not promotion of automatically derived pitch to gold. Independent melody quality validation remains open.

## Resource decisions

Use installed root .venv and preserve CUDA Torch. Twelve single-thread CPU processes for independent raw feature extraction; GPU for neural controls and optional raw MERT. Compact cached contours/features, bounded audio contexts and sequential service jobs. Artifacts ignored; original data referenced in place. Existing v1 service is left alone on 8765; v2 uses 8766.
