# Methods, evidence and learning contracts

## Scope and data

The system learns Hindustani concept labels from the existing corrected combined-development snapshot. It reads original corpus paths without modifying them. Duplicate/parent groups are assigned roles before windows. Approved administrative spelling aliases are inherited; unknown artists and broad concepts remain unresolved. 1,802 assets map to 332 training, 28 selection, 29 calibration and 21 OOD-calibration duplicate/parent groups. The benchmark is not artist-disjoint for HF. Sealed final/OOD tests are not opened. The separately protected handpicked set is external development only.

The imported MERT development matrix is checksummed. Raw pitch features and MERT windows join by asset identity and start time; unmatched joins fail. Every original source checksum is verified before extraction. No supplied tonic, pitch or phrase labels enter v2 prediction features. Structurally valid annotations are not treated as musical gold.

## Audio and gain

FFmpeg decodes an arithmetic channel mean and continuously resamples to 44,100 Hz. Decode buffers and candidate tonic contexts are bounded; only compact contours and features accumulate. For a real context x, RMS r = sqrt(mean(x²)). If r < 10⁻⁵, it is near-silent. Otherwise gain g = min(0.1/r, 10, 0.99/max|x|). Apply y=gx; do not deliberately clip or normalise padded samples. Melodia receives real samples in nonoverlapping 20-second analysis blocks. No zero padding contributes observations to the feature vector. Short/voiceless windows explicitly have no prediction.

## Automatic melody and octave-robust tonic

Essentia PredominantPitchMelodia operates at 44,100 Hz, Hann/spectral defaults inherited from the installed algorithm, frame 2,048, hop 256, F0 range 65–1,200 Hz, EqualLoudness, guessUnvoiced=false. Retain every eighth output frame, spacing 2,048/44,100≈0.04644 s. F0>0 defines estimated voicing; confidence is saved for inspection, not called calibrated probability. Context boundaries remain gaps where continuity cannot be assumed.

Keep up to seven deterministic hash-selected real contexts across the recording. TonicIndianArtMusic searches 65–500 Hz on each. No-peak failures are recorded. For observations f, phases are θ = (1200 log₂(f/55)) mod 1200. Choose the observation with most neighbours within circular distance 50 cents, then take its neighbourhood’s circular mean. Display one representative of this pitch class between 65 and 130 Hz. This **does not establish the lead singer’s octave**. Agreement is the supporting observation fraction, not expert confidence. No valid tonic means no relative-feature prediction. Multiplying Sa by two cannot shift the folded feature matrix.

The prior numerical implementation exposed floating-point bin-edge differences on exact tones. Round relative cents to 10⁻⁶ cents before bin assignment. This is numerical stabilisation, not an assertion of microcent acoustic accuracy. Verified original acoustic contours were reused to regenerate all 1,802 feature vectors after this correction; raw signals and tonic observations were unchanged.

## Musical feature vector: 724 values

For valid F0 p(t), c(t)=1200 log₂(p(t)/Sa), folded pitch φ(t)=c(t) mod 1200. Windows start at 0,15,30,… seconds and contain at most 30 real seconds, ending with the first window reaching recording duration. At least two estimated voiced seconds and a tonic are required.

- Pitch occupancy: 60 bins of width 20 cents, normalised to unit sum (60).
- Time-delayed melody surfaces: quantise nearest semitone, and count valid pitch-bin pairs separated by 0.25,0.5,1,2 seconds. Each 12×12 surface is separately normalised. Reject temporal pairs with inconsistent timestamp spacing; estimation discontinuities at ordinary analysis-block boundaries can still remain (576).
- Adjacent movement: 49 bins covering clipped ±1,225 cents (49).
- Ascending (>25 cents), descending (<−25), near-level (|Δc|≤25) destination pitch profiles: 12 bins each (36).
- Estimated voiced fraction, voiced-duration fraction clipped to 30 seconds, near-level movement fraction (3).

Take square roots of the normalised count features, then append quality measurements: 60+576+49+36+3=724. This retains coarse sequential movement; it is not a learned grammar or verified pakad detector. Output spacing does not establish corresponding pitch-estimation precision.

## Fitting and model selection

Controls were fixed before the new external outputs: pitch MLP, pitch+4,096-dimensional frozen MERT fusion MLP, pitch ridge. Fit training-only weighted means/scales, floor scales at 10⁻⁴, clamp standardised coordinates to ±8. An asset’s total weight is divided by its parent’s asset count and its class’s independent-parent count; normalise weights to mean one. This stops a long performance or many excerpts from creating thousands of independent votes.

Selected pitch MLP: Linear(724,256), LayerNorm(256), GELU, dropout0.4, Linear(256,128), LayerNorm(128), GELU, dropout0.4, Linear(128,61). Trainable parameters: 185,600+512+32,896+256+7,869=227,133. Fusion input is 4,820 and has 1,275,709 parameters. Ridge includes an intercept and solves a weighted regularised least-squares one-hot target with penalty0.1; intercept unpenalised, 44,225 coefficients.

MLP: float32, CUDA when available, CPU fallback, seed2026, AdamW lr5e−4/weight decay0.01, standard betas/epsilon, 80 epochs, batch128, cross-entropy label smoothing0.05, gradient norm limit5. No waveform augmentation or encoder fine-tuning. Select epoch/control by selection-group macro recall then accuracy; earliest tie retained. LayerNorm and dropout are removed from training behaviour during evaluation. Numeric weights/scaler/class order/configuration/source hashes and copied fitted Python snapshots are saved with payload checksums. Package versions are recorded and snapshots are checked when loading. CPU fitting/reload is tested. Different architectures and feature protocols cannot silently load each other.

Selection, calibration and inference use the same overlap-normalised real-duration weighting: divide every timeline interval equally among successful windows covering it, then compute their weighted score mean. For multiple assets of one source parent, average asset scores; their absolute offsets remain unknown, so never concatenate HF excerpts. Temperature minimises selection-group NLL (log-temperature bounded −2 to4). Because temperature is applied to windows before averaging, a recording’s aggregate ranking can change: selection top-1 is 19/28 before and 18/28 after temperature. The preliminary 001 experiment used a different internal weighting rule; 002 corrected it, and 003 retrained the same declared controls from final stable fitting sources. Both earlier experiments are preserved, not silently overwritten. No new control/hyperparameter choice used external outcomes. No accuracy or coverage guarantee is asserted.

## Uncertainty and evidence

On 29 independent calibration groups, residual s=1−score(true class). The calibration quantile uses rank ceil((n+1)(1−α)), α=0.1; if the rank exceeds n, use q=1 (the full score range), rather than under-covering a tiny calibration sample. Candidate set C(x)={k:1−score(k)≤q}. Sparse data/domain shift and the aggregation limitation prevent claiming universal conformal coverage; outputs are empirical candidate sets, not certified probabilities. Rare classes lack per-class calibration. The interface may show the leading candidate while the identity remains unresolved. A supported model hypothesis additionally needs at least two training parents, three true-class calibration parents, ten predicted-class calibration groups, a Wilson 95% precision lower bound of at least0.7, and an unambiguous candidate set. This is an empirical development gate, not an independent deployment-precision certificate; the current data cannot pass it. Fit an additional maximum-score floor on the 21 OOD-calibration groups so at most floor(0.1N) score above it (strict nextafter handles ties). Its observed fit false-known fraction is 2/21, not independent unknown-rejection performance. Final OOD tests remain sealed.

Evidence includes actual scores/timestamps, automatic pitch occupancy, and ablation Δk = score_k(original)−score_k(group replaced by training mean). Ablation is model sensitivity, not causation. References are training-only, ranked by cosine of standardised input features; exclude known same checksum/parent and limit distinct groups. Retrieved similarity does not prove a raag. Reference playback is limited to saved permitted windows. No generative LLM supplies acoustic identity or unsupported claims about ornaments, nyas or pakad.

## Active-learning loop

Learning defaults off and is explicitly enabled by a user. A reviewer supplies the label and valid real interval; only complete usable windows inside that interval can train. Corrections first enter SQLite as staged records, binding audio checksum, analysis checksum, feature checksum and reviewer. Provisional new concepts have separate IDs; existing/withheld names cannot be silently introduced as aliases. A single novel parent does not establish reliable support for a new class.

Review suggestions rank entropy, window disagreement and margin, with class-diversity preference and exact-file deduplication. Known protected observations are excluded; unknown observations still need duplicate screening. Suggestions never become labels automatically.

Consolidation requires a second explicit authorisation. Reuse the conservative original/source/external/approved-feedback fingerprint screen. Protected matches, inadequate fingerprints and conflicting multiple groups are refused with reasons. This screen is heuristic, not certification of independence. Re-encoding or renaming does not grant eligibility. Any evaluation reclassification needs a new explicitly reviewed experiment, not a UI override.

A candidate replays all original training plus still-authorised earlier feedback. Use the already selected model family, the same internal development roles, and no external labels. Check both selection and calibration accuracy/macro recall against the active version; maximum allowed drop0.02. This repeated use makes development checks regression monitors, not an indefinitely fresh benchmark. Failed gates retain the active release. Publication verifies payloads and episode provenance and atomically checks learning permission, parent release and feedback status before activation. Rollback verifies the target release; withdrawal cannot remove evidence from an active release without rollback, and withdrawn evidence blocks later reactivation. SQLite records remain local/ignored.

## Runtime and reproducibility

Local Flask service, loopback-only Host check and per-process mutation token, one background worker, bounded uploads/disk reserve and surfaced failures. Do not publish this development server as a public authenticated service. Audio paths and human notes are local. CUDA used for fitting; the selected small pitch model is portable and serves on CPU. Essentia analysis is CPU work. Existing source caches/encoder are referenced, not duplicated or modified. Full runs were explicitly user-authorised.

FFmpeg/system libraries, CUDA kernels and automatically estimated contours can vary across environments. Source hashes, package pins and recorded runtime diagnostics support reproduction, not bitwise portability across hardware. Model and feature caches remain local artifacts. Browser visual checks were unavailable in this session; live HTTP and automated mechanics are verified separately.

## Primary references

- [Essentia Melodia](https://essentia.upf.edu/reference/std_PredominantPitchMelodia.html), [tonic estimator](https://essentia.upf.edu/reference/std_TonicIndianArtMusic.html).
- [Gulati: Computational Approaches for Melodic Description in Indian Art Music Corpora](https://compmusic.upf.edu/phd-thesis-sankalp): pitch/melody and time-delayed representations provide method context; no published accuracy is transferred to this implementation.
- [Saraga organisation](https://mtg.github.io/saraga/organization.html): original/derived annotation distinction.
- [Explainable deep learning for raag identification](https://arxiv.org/abs/2406.02443): motivation for temporal/musical evidence; architecture and results here are our own.
