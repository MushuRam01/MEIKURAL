# V4 music preparation

The build guide has been read in full. The original dataset pass packaged recordings, sidecars, labels, protected roles and exact chunk intervals. This addition implements the audio preprocessing that was still missing. It does not train an encoder or start an agent.

```mermaid
flowchart TD
    A[Versioned source registry and read-only audio] --> B[Decode full recording: mono 22050 Hz]
    B --> C[One global Sa: full unpadded audio resampled to 44100 Hz]
    C --> D[Distributed retries if full estimate fails]
    B --> E[Absolute melody contour in bounded 20-second blocks]
    B --> F[Zero-start 30-second windows, 15-second stride]
    C --> G[Tonic-relative STFT and melody descriptors]
    D --> G
    E --> G
    F --> G
    G --> H[Atomic payloads, masks, receipts and derived SQLite registry]
    H --> I[Fitting-only melodic reference index after complete coverage]
```

Run from the repository root using the existing environment:

```bash
# Full experimental music preprocessing, resumable; NO model training.
.venv/bin/python3 data/v4/prepare_music.py --all

# Check the same completed scope and source/payload checksums without recomputing audio features.
.venv/bin/python3 data/v4/prepare_music.py --all --verify

# Bounded mechanics check on the known 20-second fitting clip used during delivery.
.venv/bin/python3 data/v4/prepare_music.py --limit 1 \
  --performance-id hf-2c27fa7321d20f2802883193
```

`--all` means all assets in the configured admitted development roles, not all audio recursively discovered in the source tree. Defaults cover the same 1,802-asset development inventory used by V3, with its original role protections: fitting, selection, calibration-fit, policy-validation, release-audit and the three development-unknown roles. It does not use V3 model weights or restart V3. `--roles fit selection` restricts a run explicitly. `--limit N` is measured in complete recordings, not seconds or windows, and marks the run partial. An explicitly requested ID outside those roles is refused. Sealed tests, external handpicked recordings, quarantined and unlabelled material stay in the source registry without bulk feature extraction or fitting admission.

Settings are in `AI_system_v4/configs/music.json`; numeric audio/STFT/Sa parameters come from the frozen `data/v4/preprocessing.json`. No dependency changes are required. The implementation imports the historical normalization, Sa wrapper and frequency interpolation functions read-only; its historical negative-start window iterator is not reused. PredominantPitchMelodia extraction reuses the existing melody helper. Existing V2/STFT feature files are not silently reused: their window, tonic, pitch-resolution or preprocessing conventions differ.

## Outputs and invariants

Everything new is under `data/v4/music/<preprocessing-hash>/`:

| Output | Purpose |
|---|---|
| `protocol.json` | Settings, dependency/code hashes, decoder version and source dataset identity. No encoder dimension enters the extraction protocol. |
| `recordings/<id>/tonic.json` | One selected Sa for the recording, method, full/retry observations and explicit failures; no arbitrary default. |
| `recordings/<id>/contour.npz` | Nominal timestamps, absolute Hz, confidence, voiced mask, block boundaries, continuous relative cents, stable-note candidates and performance descriptor. |
| `recordings/<id>/chunks/<chunk-id>.npz` | Float16 `stft` when available, Boolean frame mask, sample bounds, onset-strength proxy, chunk descriptor and block-validity mask. |
| `receipt.json`, `COMPLETE.json` | Atomic recording completion with payload checksums. Interrupted recordings are retried; completed recordings are validated and reused. |
| `registry.sqlite` | Derived copy of the immutable registry with measured tonic and feature-to-recording/chunk mappings. Relative source paths remain resolvable. |
| `status.json` | Counts, per-recording failures, CNN concept coverage, unavailable features and explicit partial/full scope. |
| `fitting_baseline.json`, `fitting_baseline.npz` | Availability report and training-free reference arrays with exact performance/chunk/parent IDs, validity masks and checksums. No partial fitting index is published on missing receipt coverage. |

Original `data/v4/versions/v4_dataset_001/` and its null estimated-tonic fields are not rewritten. Measured tonics live in the derived registry. Source tonic/pitch sidecars are preserved as diagnostic metadata and never read into these measurements. The derived SQL query view continues to hide truth and provided tonic. A source checksum change or altered completed payload is an error; it is not silently accepted as a cache hit. Changed preprocessing/code produces a new cache namespace, so future encoder and reference-index versions must bind that exact protocol.

Audio is normalized using the historical -20 dBFS RMS target, maximum 20 dB gain and 0.99 peak ceiling. Whole-recording Sa uses every real sample without padding. If that estimate fails, up to three distributed 60-second contexts are retried; at least two estimates must agree within the configured 50-cent cluster. These are engineering validity checks, not calibrated musical confidence. No reviewed tonic overrides were supplied or automatically inferred from the provided annotations; a future correction/admission interface must create a new preprocessing/index version.

Here, a recording means the available audio asset. A Saraga full recording has one full-recording estimate; an HF excerpt has one estimate for that excerpt. Missing full YouTube performances and unknown absolute excerpt offsets are not reconstructed. Sibling excerpts are not concatenated or assigned an invented common tonic/chronology; parent IDs still control splits and reference diversity.

Chunks use the frozen zero-start 30-second/15-second-stride index, including tails with at least five real seconds. STFT is Hann, 8192-point FFT/window, hop 512, centered with constant padding. Magnitude is interpolated onto 240 tonic-relative rows from -1200 to below 4800 cents in 25-cent steps, clipped to an 80 dB range and scaled to [0,1]. Each payload has shape 240 × 1292; padded-frame columns are zero and the frame mask is mandatory. Existing inverse-overlap duration weights remain in the chunk registry for later performance-level training.

Absolute pitch uses 44.1 kHz, frame 2048, hop 256, 65–1200 Hz, 20-second blocks and native positive-pitch voicing with nonnegative raw confidence. Confidence is retained as quality evidence, not interpreted as a probability or subjected to an unvalidated 0.1 cutoff. Independently extracted block boundaries are preserved, and note transitions never bridge those boundaries or unvoiced gaps. Continuous contours retain missing relative pitch as NaN with an explicit mask. There is no fallback zero-pitch or default-Sa evidence. If global Sa fails, the pipeline retains absolute pitch and onset proxies but omits the CNN input and relative descriptor. Source audio remains available for future absolute spectrogram tools.

The training-free descriptor has 267 coordinates: 120-bin octave-folded pitch occupancy, three register fractions and 12×12 stable-note transitions. Each present block is L2-normalized, combined with fixed equal weights and normalized again. Stable-note candidates require at least 80 ms and at most the configured 50-cent grid tolerance; raw cents remain available. Missing blocks have explicit validity flags. A later similarity tool must intersect both masks and renormalize shared blocks; it must not interpret missing transitions as measured absence. Performance descriptors use the chronological contour once, avoiding overlap duplication.

The fitting-only index retains every admitted fitting concept in the inventory. It lists assets excluded for insufficient voiced pitch/Sa and reports CNN support by concept rather than dropping unsupported classes silently. Descriptor coverage is not raag-recognition accuracy. No supervised chunk labels, pakad, theka, lehra, vocal purity or gold musical roles are manufactured.

## Verification and remaining scope

Focused tests cover full-waveform tonic scope, failed/default-free tonic handling and retry consensus, block/gap-safe descriptors, real STFT shapes/tail masks, missing-tonic absolute outputs, cache reuse/corruption refusal and fitting-only reference coverage. Actual short fitting recordings also exercise FFmpeg, Essentia, Melodia, STFT and SQLite. Exact delivery results are in `music_preparation_checks.json`.

The full corpus extraction has not been launched. Estimates remain experimental without an independently reviewed Sa/pitch reference. The guide's CNN training sweep, embedding spaces, upload/discovery interface, reviewed tonic corrections, musical tools, Qwen orchestration and Studio remain separate implementation work. Textbook ingestion/review has its own intake documentation; this music command does not modify books or invent musical rules.
