# Repository review for V3 ideation

29 November 2026. Review and discussion starting point; V3 architecture and training plan are not finalised. The user requested review of STFT, V1 and V2 before ideating and building V3. The existing `AI_system_v3/` directory is empty.

## Existing generations

| Generation | Representation and model | Evidence and limits |
|---|---|---|
| `STFT_trial/` | Seven-class spectrogram CNNs. Its ver1 aligns each window to estimated Sa; ver2 uses recording-level Sa; ver3 uses native STFT without tonic alignment. | All three saved histories contain 30 epochs. Final training accuracies: 98.13%, 99.63%, 96.00%. These are fit metrics; the documented setup has no internal holdout. Its internal ver3 is separate from the proposed new system V3. |
| `AI_system/` (V1) | Frozen MERT summaries, exact retrieval, then balanced ridge heads; experimental melody/phrase evidence, local app and reversible reviewed learning. | Retrieval external top-1: 4/20 for each profile. Supervised primary/combined leading-candidate top-1: 6/20 and 4/20. Shared inventory, cache and protection utilities support V2. |
| `AI_system_v2/` | Automatic Melodia pitch and octave-folded tonic; 724 pitch/movement/quality features per window; selected 724→256→128→61 MLP. | Base `raag_v2_003`: external leading-candidate top-1 11/20, top-three 15/20, 2,567 usable windows and zero failures. Reused external development data, not blind testing. No whole-file identity passed acceptance gates. |

V2 selected pitch MLP over pitch ridge and pitch-plus-MERT fusion internally: raw selection accuracy 19/28, 16/28 and 7/28 respectively. The selected model's temperature-adjusted selection accuracy is 18/28; separate calibration accuracy is 15/29. This fusion result does not establish that every fusion approach will fail.

Sources: [STFT guide](../../STFT_trial/README.md), `STFT_trial/models/ver*/history.json`, [V1 guide](../README.md), [V2 results](../../AI_system_v2/docs/results.md), and local frozen V2 release/report payloads.

## Constraints visible in code and artifacts

- Development roles contain 332 training, 28 selection, 29 calibration and 21 OOD-calibration parent/duplicate groups. Unknown HF artists prevent a performer-disjoint claim; groups are not verified independent performers.
- Of 61 classes, 11 have only one training parent group and four have two. Additional overlapping windows do not create independent recording support.
- Known calibration covers 24 classes: 20 have one group, three have two and one has three. Acceptance requires at least three class calibration groups and ten groups predicted as that class. No class has ten such predictions; the maximum is two. A supported identity cannot currently pass that rule. Lowering a threshold would not supply the missing evidence.
- `features.vector` retains pitch occupancy, delayed pitch-pair surfaces, interval distributions, directional profiles and quality statistics. It captures limited temporal relationships but discards the full phrase sequence before the MLP. Runtime averages window scores with overlap-normalised real-duration weights; it does not learn long-range phrase grammar.
- One estimated recording-level tonic conditions the features. Octave folding handles octave equivalence; a wrong tonic pitch class remains consequential. Pitch confidence is cached, but vectors consider finite positive pitch values voiced without confidence weighting. Neither issue has been independently measured against reviewed pitch/Sa references here.
- Whole-recording labels supervise individual windows. A correct aggregate candidate does not demonstrate correct identity for every passage.
- Feedback already implements staging, protected-source screening, replay, regression checks, versioned activation and rollback. Its mechanics have tests; real learning benefit has not been measured.
- V2 depends on V1 catalogues, corrected development snapshots, shared utilities and protection artifacts. A fresh checkout needs ignored local artifacts described in its guide.
- The STFT README says ver2 was not trained, while its saved checkpoint and completed history exist. That paragraph is stale historical documentation; no historical files were changed.

## Discussion directions

These are hypotheses for discussion, not selected model specifications.

1. Define the task and success measures: classical whole-performance ranking, short-passage recognition, mixed/film material, reviewed learning, or deployment. Their evidence requirements differ.
2. Keep V2 as a frozen comparison. Review class support and design separately versioned development/calibration roles, preserving sealed final/OOD evaluations and protected external material. Fresh independent evaluation needs its own provenance and overlap audit.
3. Measure melody/Sa quality on independently reviewed development passages before selecting a replacement extractor or adding uncertainty handling.
4. Compare a small sequence-aware melody model against current statistics using internal selection only. Phrase order is a plausible missing signal, not a demonstrated cause of the observed errors.
5. Reuse the working interface, protection and release mechanisms where appropriate. Put new experiment code under `AI_system_v3/`; retain earlier systems and frozen artifacts. Reuse compatible caches through recorded identities rather than copying audio or altering old protocols.

Before implementation, the agreed change must cover roles/manifests, feature/cache identities, fitting/selection, aggregation/calibration, saved releases/inference, evaluation, feedback compatibility, interface callers, focused tests and documentation. No new implementation, extraction, fitting, external evaluation or feedback consolidation was launched during this review.

## Verification

- `.venv/bin/python3 -m pytest -q AI_system_v2/tests AI_system/tests`: **70 passed in 5.12s**.
- `.venv/bin/python3 AI_system_v2/scripts/verify.py`: passed group-role separation, training-only references, protected exact-checksum exclusion, upstream NPZ and fitted payload/source snapshots, and frozen report/release identities. Reports the existing allowed plot-only runtime difference in `visuals.py`.
- These establish tested mechanics and artifact consistency, not independent musical labels, exhaustive overlap safety or new recognition accuracy. No STFT test rerun, browser inspection or fresh acoustic benchmark was performed.
