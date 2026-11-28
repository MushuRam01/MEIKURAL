# Perception and model specification

All sizes below describe the proposed reference configuration. Hyperparameters are predeclared starting choices, not measured optima. [JSON specification](../configs/design_v0_1.json) and [parameter ledger](../references/parameter_budget.json) are the numeric source of truth.

![Perception hierarchy](../diagrams/02_perception.svg)

## Audio and time contract

Decode the original mix continuously at 44,100 Hz with explicit arithmetic channel mean. Preserve original duration and sample masks; peak attenuation, silence checks and optional gain-limited normalisation are deterministic. Branches use separately versioned preprocessing: backbone input preserves its pretrained frontend policy, while the melody/rhythm path may use RMS 0.1, gain at most 10 and peak ceiling 0.99. Do not silently change backbone gain to match another branch. Keep original loudness as a quality observation, not a raag cue.

The master clock maps all derived frames to half-open source intervals. Encoder audio is 24 kHz. Pitch is sampled onto a 100-Hz analysis grid with voiced/unvoiced masks; interpolate only inside valid voiced runs with source gaps at most 20 ms. Rhythm uses a 128-bin log-mel stream at 24 kHz with a 10-ms hop and explicit FFT/frontend parameters in the extraction protocol. Initial rhythm FFT is 2,048 with Hann window, power spectrum and log(1 + power); mel range 30–12,000 Hz. Acoustic outputs are aligned to 25 Hz using measured receptive-field centres, never guessed frame indices. An encoder's nominal label rate must be confirmed by an impulse/timing fixture before deployment.

Local contexts are 30 seconds with 15-second stride, starting at zero. Only real samples contribute. Short audio is padded and masked, never dropped merely because it is short. Boundary effects are recorded. Stitch overlapping contextual frame outputs using a fixed positive triangular time weight `max(1e-3, 1 - abs(2*u - 1))`, where u is the frame's position in its actual context. Normalise contributions at each source frame and use each real interval once in aggregation. Identical stitching is used in training, calibration, policy evaluation and inference.

This is offline full-performance analysis. It can use future context. A causal/live version would require a separate model, protocol and evaluation. HF clip indices cannot create chronology between excerpts with unknown offsets.

## Foundation branch

Primary candidate: **MuQ-large-msd-iter**, frozen first, producing 1,024-dimensional contextual frames. It is a musical representation candidate, not a prevalidated raag recogniser. The existing pinned MERT-v2-30s is the required acoustic control; V2's pitch-only features/head are the required statistical control. Select representations on internal development evidence, including unknown-class and performer/style stress tests, rather than their published generic benchmarks. [Official MuQ card](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter).

The exact proposed checkpoint revisions and metadata are in [model pins](../references/model_pins.json). The MuQ candidate uses a 12-layer, 1,024-hidden conformer and nominal 25-Hz label rate; initially use its final encoder hidden state. Its nested configuration contains 24 layers, but the [inspected wrapper](https://github.com/tencent-ailab/MuQ/blob/28847ea50cd31ac4b8b6a7dacc051ad7d1c7606a/src/muq/muq/models/muq_model.py#L134) overrides that with `encoder_depth=12`. Verify actual exported shape/timebase in block B2. If that interface fails, stop the candidate rather than fabricate matching frames. Adapter choice and layer pooling are selected in bounded experiments, with new identities.

Do not equate checkpoint tensor totals with deployed encoder parameters: upstream training heads/buffers can differ from loaded inference modules. Locally recorded MERT weights have 632,295,808 stored tensor elements; HF API metadata currently reports 632,429,312. Preserve the existing pinned file and manifest rather than replacing it. Record actual loaded module counts during implementation. MuQ API tensor total is 333,440,416. No checkpoint was downloaded for this design.

## Melody and multiple Sa hypotheses

Initial F0 baseline is installed Melodia on the original mix, retaining confidence and gaps. RMVPE is a **gated vocal challenger**, not a generic instrumental replacement; its checkpoint, code revision and weight rights require admission before use. Compare both against independently reviewed development contours; instrumental lead estimation needs its own validation. Separation is an optional diagnostic experiment, not a mandatory dependency or an assumption of clean stems. [RMVPE paper](https://arxiv.org/abs/2306.15412).

Generate recording-level tonic candidates from deterministic distributed audio contexts using the existing tonic estimator and pitch/drone salience observations. Keep at most three pitch-class hypotheses, their octave alternatives, coverage and uncalibrated support. Repeated guesses from one recording are correlated evidence. A null tonic remains null. The current Essentia scalar API is not a posterior: collecting candidates across contexts is distinct from obtaining validated probabilities. A learned tonic posterior may be added only with reviewed Sa training/select/audit references. [Estimator interface](https://essentia.upf.edu/reference/std_TonicIndianArtMusic.html).

The melody input has exactly 32 channels per 10-ms frame:

| Features | Channels |
|---|---:|
| Absolute log F0, delta cents, acceleration, voiced confidence, estimator agreement, log energy, onset strength, frame-valid flag | 8 |
| For each of three Sa hypotheses: sine/cosine of relative cents at harmonics 1–3, hypothesis support, relative-feature-valid flag | 3 × 8 = 24 |

Missing alternate estimates have an explicit mask; no second estimator is implied by the agreement channel. Derivatives require adjacent valid voiced frames. Preserve raw F0, confidence, cents, candidate IDs and time intervals separately for plots and contour matching. The neural representation is not quantised into assumed swara truth. Joint augmentation of audio and tonic by the same transposition should preserve relative features; deliberate wrong-tonic perturbations test sensitivity rather than supplying a guessed correction. Absolute-pitch and acoustic-channel ablations test performer/instrument shortcuts.

## Sequence hierarchy

| Module | Input → output | Parameters |
|---|---|---:|
| Acoustic projection | 1,024 → 384 per 25-Hz frame | 393,600 |
| Melody stem | Conv1D 32→128, k5/s2; 128→128, k5/s2; 128→384, k1 | 152,192 |
| Rhythm stem | Conv1D 128→64, k5/s2; 64→128, k5/s2; 128→384, k1 | 131,648 |
| Fusion gate + modality embeddings | Concatenate three 384-D streams and three reliability scalars → three masked gate weights | 4,620 |
| Local transformer | 6 pre-norm layers, width 384, 6 heads, FFN 1,536, maximum 750 tokens | 10,646,784 |
| Performance transformer | 4 corresponding layers over at most 512 chronological phrase tokens | 7,097,856 |
| Shared embedding projection | Linear 384→256, affine LayerNorm, then L2 normalisation | 99,072 |
| Phrase/performance attentive pools | Two independent linear 384→1 scorers | 770 |
| Section / role heads | Each 384→128→outputs; 8 / 10 outputs | 50,312 / 50,570 |
| Phrase/section boundary, rhythm, quality | 384→2 / 6 / 5 | 770 / 2,310 / 1,925 |
| Known cosine classifier | 61 × 256 weights + one log scale | 15,617 |
| **Custom total per member** | Reference 61-class configuration | **18,648,046** |
| **Three ensemble members** | Seeds 2026, 2027, 2028; shared frozen encoder cache | **55,944,138** |

Convolutions have biases and GELU activations between layers. Use symmetric padding two for k5 and mask-aware receptive-field accounting, giving 100→50→25 Hz. Linear hidden heads use GELU. Fusion masks absent/unreliable branches before softmax; all-missing frames produce no evidence. Quality scalars are themselves estimates with provenance. Add learned modality embeddings before the weighted sum. Pre-norm transformer layers use biased QKV/output/FFN, GELU, dropout 0.1 and two affine layer norms. Timestamp RoPE has no learned parameters; the head dimension is 64. There are no extra learned positional/CLS tokens or terminal norms in this count.

The count per transformer layer is `12*d*d + 13*d`. The ledger was checked against corresponding PyTorch meta-device module shapes without allocating weights or processing audio. A later implementation must assert its count against the ledger and version any deviation. Backbone, optional adapters, calibration and LLM are excluded.

Boundary outputs are phrase and coarse-section change scores at 25 Hz. Initial phrase proposals combine learned boundaries, voiced pauses and contour change; enforce 2–20 seconds as an engineering proposal, permitting clipped shorter edge phrases. Never call a proposal a musically verified phrase. Pool local states into 384-D phrase tokens, preserving time, quality, role and section evidence as associated metadata. Performance transformer consumes chronological phrase tokens with continuous timestamp positions. Longer sequences use 512-token blocks, stride 256, stitch overlapping phrase states once, and apply a masked attentive pool over the complete phrase-state stream. Implement pooling with an exact stable streaming softmax accumulator to bound memory.

The 256-D embedding and cosine classifier operate on pooled contextual performance states. Phrase-level classifier scores are weak hypotheses until separately validated; whole-performance labels are not copied to every phrase as gold. Fragment inference uses the same pipeline, but calibration is duration-stratified. Broad or changing raag material can stay ambiguous; a mixture output requires separate reviewed mixture evaluation.

## Structure and role outputs

Initial eight coarse section classes: alap, jor, jhala, bandish-or-gat, improvisation, percussion-solo, transition, nonmusic-or-other. This is a provisional ontology for mapping reviewed source labels; bandish/gat subtype and other traditions are retained in raw annotations. Map only when reviewed; unmatched labels are masked, not forced into “other.” A separate format hypothesis controls presentation and optional soft transition priors, never a hard universal sequence. Report the ontology version with every segment.

Ten overlapping roles: lead-voice, lead-instrument, tabla/percussion, drone, repeated-melodic-accompaniment, free-rhythm-exposition, rapid-melodic-elaboration, speech/noise, theka, lehra. The last two remain unavailable until reviewed task supervision and task-specific performance justify them. Missing labels are not negative labels. Section CE, role masked BCE and timing losses use different valid-label masks.

Six rhythm outputs: beat event, sam event, pulse-present, log metric tempo, log surface density and tempo-valid probability. Event outputs are trained at 25 Hz and decoded with duration-aware cycle hypotheses. Taal candidates can be derived from beat/sam/repetition relationships plus reviewed pattern references; no dedicated unsupported all-taal classifier is implied. Distinguish tempo from surface note/stroke density.

Five quality outputs estimate voicing reliability, tonic consistency, lead dominance, decode quality and coverage. Deterministic decode validity and masks remain authoritative; learned quality cannot make invalid audio valid. Each quality task needs a defined reference before its loss is enabled.

## Later adaptation and controls

Only after frozen controls and reviewed pitch/Sa validation: trial rank-8 query/value adapters in the final four 1,024-D backbone blocks, alpha 16, dropout 0.05. This adds 131,072 parameters if those exact Q/V projection shapes exist; verify named modules and actual count first. New encoder weights invalidate all embedding-dependent caches, novelty calibration, centroids and discovery clusters. Re-extract permitted references, recalibrate and compare regressions under a new release.

The larger head may overfit this small corpus. Mandatory smaller controls are V2 pitch MLP, frozen acoustic + linear head, and melody-only local transformer without performance layers. Extra compute supports controlled seeds, cross-fitting and error analysis; it does not justify training a foundation model from scratch on approximately 44 hours of core audio.
