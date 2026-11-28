# Implemented end-to-end research system

29 November 2026. Active config: `AI_system/configs/system.json`; active base artifacts: `AI_system/artifacts/system/system_v3/`. This document describes implemented methods, not the complete scientifically validated target. Existing STFT trials, stage1_v1 and frozen retrieval results are retained.

## Entry points and ownership

`python3 AI_system/run.py` exposes build/train/evaluate/status/serve/annotations/phrase-pilot/analyse/validate-melody. The wrapper sets its import path. Root requirements.txt delegates to AI_system/requirements.txt, the active dependency list; historical CNN requirements remain historical. Installed CUDA Torch 2.9.0+cu126 was preserved. Only Flask and its small dependencies were newly needed; Essentia/Numba were already installed and are now explicit dependencies.

New code is grouped into models, music, inference, feedback and ui; shared decoding, cache, index and metric implementations are reused. Scientific extraction dependencies and frozen index/query/evaluator files were not refactored, since that would invalidate published identities. The small dataset/supervision audit scripts remain re-runnable maintenance tools rather than production entry points.

## Supervised data and roles

The corrected external/artist protection overlay remains mandatory. Training contains 60 primary assets / 60 parent groups / 39 classes, or 1,450 combined assets / 332 parent groups / 61 classes. Source excerpts from a parent are not independent performances. Combined HF performers remain unknown.

Original known validation parent groups are deterministically stratified by concept and split into new **selection** and **calibration** roles, recorded in development.json. Primary has two selection groups and four known calibration groups; combined has 28 and 29. Singleton validation classes are assigned deterministically to one role, not duplicated. Unseen ordinary validation groups join the OOD-calibration diagnostic role. Additionally 100 designated source-learning-pool OOD-validation clips (18 groups) are encoded; six reserved original-test counterparts and all final OOD/test data remain protected. Combined OOD calibration totals 21 groups after the three unseen ordinary-validation groups. This changes the experimental protocol from the earlier retrieval validation denominator; internal scores are not directly comparable across those protocols.

No calibration, selection or protected external row enters scaling, class prototypes or supervised fitting. Parent groups crossing roles are refused. Feature payloads and stage/protection identities are checked. Rows with failed features stop fitting until their denominator handling is reviewed.

## First control: recording-balanced linear head

The historical system_v1 control uses a 4,096 → C linear layer, train-fitted weighted mean/standard deviation, feature clipping to [-8,8], AdamW (lr 0.001, weight decay 0.1), batch 256, 60 epochs, seed 2026. Each training class receives equal total weight; each duplicate-linked parent within a class receives equal weight; assets within that parent receive equal weight; windows within an asset are weighted by their valid duration. Weight means are normalised to one. Whole-recording labels are weak labels, not verified positive annotations for every window.

Selection uses parent-group macro-F1, then balanced accuracy, then earliest epoch. Calibration and external outputs do not choose the checkpoint. This control remained weak and is preserved under system_v1 rather than overwritten. latest.pt stores optimizer/model/epoch/config state; portable inference uses numeric NPZ weights with allow_pickle=False.

## Active control: parent-balanced ridge linear model

Raw frozen cosine did not separate same/different-raag pairs well in the bounded training audit. To test strong regularisation without another encoder run, system_v3 averages valid window features within each asset and averages asset vectors within each duplicate-linked parent. Each class has equal total parent weight. For weighted parent vectors P_g, fit mu and sigma using those training parents only; sigma has floor 0.0001. Transform individual inputs as z = clip((x-mu)/sigma, -8, 8).

For training design Z, one-hot targets Y, and inverse-class-frequency parent weights w (mean one), set A = diag(sqrt(w)) Z and B = diag(sqrt(w)) Y. Solve

    W = A^T (A A^T + lambda * d * I)^(-1) B

where d is the number of retained coordinates. This is a regularised supervised least-squares classifier, not a neural-backbone fine-tune. PyTorch solves the small parent-space system on CUDA. logits = z W. No full 4,096D covariance is estimated.

Twelve internal controls are compared: full 4,096D, early-layer mean 1,024D, late-layer mean 1,024D; lambda in {0.01,0.1,1,10}. Excluded coordinates have zero weights in the saved full-size matrix. Selection uses macro-F1, balanced accuracy, then candidate order. Both profiles selected full features/lambda=0.01. All choices were frozen before the new handpicked model evaluation. Repeated small-selection comparisons can overfit; the primary selection denominator of two groups is especially weak.

The final release records Python source snapshots and package versions alongside its weights. Model profile and numeric format are explicit. The model saves weights/bias, training-only scaler, raw-space class centroids, label order/names, parent support, selected control, config/protocol/development identities, source hash and completion marker. Load checks NPZ hash, dimensions and finiteness. CUDA fitting does not make the portable numeric head GPU-dependent.

## Calibration and abstention

Temperature is selected by known-calibration parent NLL on 25 logarithmically spaced values 0.25–8. Known scores are asset duration-weighted softmax averages, then equal averages across assets within a parent. Raw-unit-space nearest class-centroid similarity supplies a second development fit check, with a fifth-percentile known-calibration floor.

For N OOD groups and allowed empirical false-known rate alpha=0.1, let k=floor(alpha*N). The top-score threshold is the sorted OOD score at index N-k-1; acceptance requires a strictly greater score. Ties therefore cannot inflate empirical fit acceptance beyond the declared count. These statistics use the same calibration data that fitted the gates; they are not independent OOD performance estimates.

At runtime:

1. Insufficient calibration groups (minimum ten known and ten OOD) → unvalidated candidate.
2. Top score below/equal to the OOD-fit threshold or centroid similarity below the known floor → unmatched to current model.
3. Fewer than two reference parents or two known-calibration parents for the predicted class → unvalidated candidate.
4. Top-two score margin below 0.1 → ambiguous.
5. Otherwise → supported model hypothesis under limited development gates.

All states retain the leading candidate for inspection; calibrated_confidence stays null. Temperature-scaled softmax is labelled comparative score. These gates are intentionally cautious, do not establish general unknown rejection, and have not been independently validated per window or on film songs. Matched references and a classifier using the same backbone are not independent confirmations.

## Raw-audio inference and time

Reuse arithmetic channel mean, continuous 24-kHz FFmpeg resampling, 30-second contexts, 15-second stride, valid-prefix masks and pretrained peak attenuation. Do not transplant old CNN RMS amplification. Existing source or protected handpicked caches can be reused for inference without granting fitting eligibility. Unregistered audio uses bounded waveform buffers and one frozen MERT instance. Explicit CPU is allowed; actual device/packages/config are hashed as runtime_feature_protocol and compared with the training protocol. Differing runtime features may be inspected but cannot silently consolidate into a CUDA-trained feature namespace.

At 5-second timeline intervals, average all overlapping valid window scores in proportion to their overlap with that interval. Missing spans stay insufficient_audio. A duration-constrained dynamic program uses log local scores, minimum dwell of ceil(15/5)=3 steps and switching penalty 1.5. Missing spans split decoding. Final edge states may be truncated at EOF. Temporal suggestions do not override local abstentions and are not claimed as learned raag grammar or evidence of real modulation. The pipeline does not automatically label a performance mixed from changing scores.

Overall ranking remains the real-duration-weighted window mean. Separately report unresolved real timeline duration, so an overall candidate does not conceal unsupported intervals. Model input/class order, timestamps, references, failures, protocol and source role are retained. Saved learning features have a SHA bound into the reviewed analysis; altered/missing payloads require reanalysis and fresh review.

## Musical evidence and annotation review

The source importer reads approved Saraga training data only. Phrase format is start, flag, duration, notes. Preserve source text/hash/line/flag and annotation scope. Published flags 1/2 yield source-manual passage candidates; flag 0 and fractional values stay uninterpreted review items. Use actual decoded end times (0.05-second audit tolerance); never trim or repair originals automatically. The strict importer produced 2,494 entries: 2,369 phrase rows plus 125 section rows. Review queue: 1,903 undocumented flags, one malformed phrase row and four intervals exceeding the sample-exact boundary. This is stricter than the earlier two-second header-duration audit.

Original-mix PredominantPitchMelodia uses 44.1 kHz, frame 2,048, hop 256, equal-loudness preprocessing, min/max 65/1,200 Hz and guessUnvoiced=false. Explicit positive F0 defines a voiced estimate; its score is not a calibrated probability. The initial 0.5 score-floor pilot rejected even a clean known synthetic tone (confidence about 0.11); it was corrected to zero rather than treating a library score as a probability. The rejected pilot is preserved. This correction was based on synthetic known-pitch behaviour, not handpicked labels.

TonicIndianArtMusic observes at most 12 evenly spaced 20-second contexts through the file, search range 65–500 Hz. Cluster estimates within 50 cents and take the most-supported cluster's geometric median; retain competing clusters and octave alternatives. One consensus is used across the file. No-peak contexts are recorded individually; a missing result has no guessed/annotation fallback. Agreement is not confidence and stable octave errors remain possible.

Pitch is stored at its fine original timestamps; relative cents = 1200 log2(f0/Sa), full register plus pitch class. Unvoiced values are gaps. Report occupancy in 25-cent bins, register quantiles and descriptive movement; output-bin spacing is not guaranteed resolving power. Blocks retain boundaries. No automatic nyas/pakad/andolan naming is implemented.

The bounded source-phrase pilot selects eight distinct training concepts with flag-2 intervals of 2–20 seconds; five usable contours were obtained, three failed. No bulk melody feature extraction was launched before independent review. Curves use a 0.1-second matching grid, at least 80% voiced coverage and no interpolated missing run over 0.5 s. Compare source/query curves with constrained DTW (20% band), 0.8/1/1.2 duration views and one-second scan steps; report register-aware and pitch-class distances separately, without transposing to fit a desired phrase. These are candidate contour resemblances to source-annotated phrases, not validated raag-specific detectors or uniqueness claims.

Supplied Saraga pitch/tonic files were not used as independent ground truth or required inference inputs. RMVPE's official repository inspected here did not expose a ready pinned pretrained checkpoint; unverified third-party weights/code were not imported into this build. Independent human review remains needed before promoting the melody/phrase branch or training a fused model from it.

### Independent human reference contract

`validate-melody --manifest ...` accepts schema `independent-pitch-reference-1`, with rows containing audio_path, audio_sha256, start_s, end_s, reviewer, provenance=`independent_human_review`, reviewed tonic_hz and at least ten time/Hz pitch_points (0 Hz means unvoiced). Audio must be in the permitted development/training pool and match its checksum; protected evaluation is refused. Replace points with independently listened/corrected observations; relabelling an automatic .pitch.txt file as human is not valid review.

Reports separate raw pitch accuracy within 50 cents, octave-tolerant chroma accuracy, octave errors, voicing precision/recall and tonic cents errors. No automatic promotion or universal performance claim follows from a small reference file. No such independently reviewed reference was supplied in this run.

## Feedback, acquisition and release integrity

Learning defaults off. SQLite stores settings, staged events, model releases and rollback/withdrawal events, separately per profile. The strict primary benchmark is read-only for new learning until a reviewed artist-group snapshot exists; the combined research profile supports ordinary consolidation.

Stage raag interval labels, Sa observations, feature notes or unsure responses with reviewer and source/analysis SHA. A model consolidation accepts only raag-label feedback; other kinds remain review records, not automatic expert gold. A complete encoder context must fit inside a labelled interval. Predictions themselves are never copied into labels.

Before admission, reject any known evaluation/calibration/quarantined checksum. Unknown audio is fully fingerprinted and screened in overlapping tiles against source and handpicked/approved-memory fingerprints. Any protected match blocks the entire candidate; too little evidence, conflicting matches or contradictory parent labels require review. A 35-second renamed WAV derived from a protected handpicked file was correctly detected by four passage tiles and refused. This is a bounded safety check, not a duplicate-independence certificate. Source paths stay referenced; no original is edited.

Explicit authorisation/reviewer are required for consolidation. Create a candidate release from replay of existing permitted training data plus selected reviewed windows. Keep the chosen representation/regularisation fixed, refit the small model on GPU, recheck development macro-F1 and accuracy (maximum drop 0.02), recalibrate using designated roles and publish only after the gate passes. New named classes are provisional and cannot silently introduce withheld concept identities or gain calibration support. A release binds model/calibration/episode hashes, parent version, feedback IDs and reviewer. DB activation is atomic; concurrent version drift or disabling learning before publication aborts activation. No real user feedback was consolidated during this build.

Rollback selects a verified published release. To withdraw evidence used by the active model, first roll back to a version without it. Withdrawn feedback cannot be staged into another release and a release containing it cannot be reactivated. Conflicting changes to original training labels require a separate registry review, not silent overwrite.

Acquisition is a transparent heuristic: 0.45 normalised score entropy + 0.35 centroid novelty + 0.2 inverse support, multiplied by usable coverage and capped at one suggestion per parent. Protected and already-training observations are excluded. No annotation-efficiency advantage over random selection has been measured. All feedback/model updates remain local and reversible.

## Interface and evidence

Flask serves a plain HTML/JS local app at 127.0.0.1:8765. POSTs require its runtime request token; non-loopback hosts are refused. One worker serialises heavy analysis/update jobs; failures are logged and shown. Uploaded files live in ignored artifacts and inherit protected roles by content matching, not filename. Playback checks source checksum before serving input/references. Inference accepts raw audio only; annotation truth is added only by the separate evaluator after prediction.

The app provides waveform audio playback, candidate timeline/ranking, experimental pitch/Sa plots, source phrase comparisons, playable training references, JSON/PNG exports, staged review, explicit consolidation/rollback/withdrawal, review suggestions and the annotation queue. Explanations are deterministic templates grounded in result fields. No LLM or invented musical knowledge is required.

The service is a loopback research application, not a public hardened server. The browser automation host was unavailable in this session. Flask test-client and live HTTP checks, JavaScript syntax checks and real plot inspection are used; no browser screenshot/interaction verification is claimed.

## Results and remaining gates

| Profile | Candidate classes | Selection groups | Leading candidate correct / 20 handpicked | Top-three recall | Decision outcome |
|---|---:|---:|---:|---:|---|
| Strict Saraga | 39 | 2 | 6/20 (30%) | 6/20 (30%) | All 20 unvalidated (calibration too small) |
| Combined | 61 | 28 | 4/20 (20%) | 6/20 (30%) | 19 unmatched, one unvalidated class |

These external development results are not a pristine blind benchmark; the set was used in historical STFT exploration. Raw candidate accuracy and accepted-decision coverage are separate. No accepted whole-file decision was validated on these files. A change of two correct performances does not establish statistically reliable improvement. All 2,567 windows succeeded for each profile.

The initial supervised AdamW control (system_v1), development ridge controls (system_v2) and final source-snapshotted release (system_v3) are saved separately. The v3 run uses the same predeclared control grid/selection rule as v2, with no tuning on external outcomes. Both use CUDA; MERT remained frozen. A real 30-second raw/cached smoke on approved training audio gave cosine 1.0 and maximum coordinate difference 0.0, with matching runtime protocol, musical analysis and five phrase comparisons. This verifies mechanics/equivalence only. Controlled-release tests use isolated synthetic fixtures; they do not improve or certify the actual music model.

Remaining evidence gates: independent pitch/Sa/phrase review, stronger known-class/performer coverage, validated musical/acoustic fusion, learned temporal grammar, real mixture/boundary annotations, independent OOD/domain calibration assessment, and measured active-learning benefit. The optional LLM is not installed. Final stage test/OOD sets remain sealed; the end-to-end software does not make those scientific requirements disappear.

## Verification and operational status

Focused suite: 53 tests passed, covering independent role assignment, parent weighting, portable model reload, calibration and sparse support, temporal overlaps/gaps, source flags, synthetic pitch/tonic/DTW, protected admission, authorised candidate retraining/publication, failed-regression retention, rollback/withdrawal, local API/token/host checks and reviewed feature hashes. Old frozen retrieval/index/extraction identities are verified unchanged. A corrected fixture omission in the last protected-folder test was fixed before final verification.

Live HTTP checks passed for analysis jobs, PNG export, reference WAV playback, byte-range input playback, missing-token rejection (403), and learning remaining off. JavaScript syntax and HTML element bindings passed; real pitch/score plots were inspected. Browser visual/interaction testing was unavailable because the automation host could not connect. Actual CPU raw-audio inference also passed; its differing runtime protocol was disclosed and blocked from silent consolidation into CUDA training memory.

The configured calibrator/scientific decision settings are bound to their fitted snapshot; changing them requires a new version. Operational UI/melody changes do not silently retrain a saved head. User feedback and settings are profile-scoped. Source snapshots preserve the exact Python implementation used in the final fitting run, independent of Git staging. Models/features/review ledgers remain ignored local artifacts.

## Frontend entry point

Start with `python3 AI_system/run.py serve` from an activated root `.venv`, then open <http://127.0.0.1:8765>. The root README is the entry point for installation and launch. The interface has three keyboard-accessible tabs: Analyse audio (file picker or local path, scores, plots, playback and evidence), Saved analyses (reopen results), and Review & learning (explicit staged feedback and reversible releases). Progress and errors remain visible across tabs. Selecting a saved analysis returns to its evidence view. File selection uploads to the local artifact area; inference starts when Analyse audio is pressed. Melody/Sa/phrase processing is optional. Learning is off initially and is never enabled by file selection or analysis.

The frontend uses the existing loopback-only Flask API and requires the local model/reference artifacts; GitHub hosts source, not a running inference service. No public deployment or authentication boundary is supplied. Frontend checks cover control bindings, unique identifiers, tab relationships, keyboard handling, visibility transitions and API delivery; browser visual inspection was unavailable.

### When feedback consolidation is refused

Saving a correction and training from it are separate operations. A fingerprint overlap with a validation/calibration/test or quarantined recording blocks consolidation even if the local file was renamed, downloaded separately or lies outside the evaluation directory. The screen report retains matched source IDs, recording groups, protected flags, experiment splits and fingerprint evidence. Refusals now name the reserved roles and matched source IDs instead of showing only the heuristic caveat. The correction remains staged unless explicitly withdrawn; a refusal leaves the active release unchanged. Matches across multiple otherwise eligible groups require identity review. Fingerprinting is heuristic, so a reported overlap is evidence for review, not independently certified musical identity. Reclassifying evaluation material requires a separate, explicitly approved versioned experiment; the frontend does not bypass this protection.
