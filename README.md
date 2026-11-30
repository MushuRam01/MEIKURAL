# MEIKURAL

A local workspace for investigating **Hindustani classical music** through audio measurements, learned embeddings, reference recordings and textbook evidence.

**V4 is the active implementation.** Studio combines selectable scratch CNNs, frozen CultureMERT and MuQ encoders, and a local Qwen3-VL-4B coordinator with allowlisted tools. You can inspect passages, compare neighbours, follow a recording's embedding trajectory, view plots and review the evidence behind a tentative conclusion.

**This is an experimental research system.** Current CNN development recognition is poor. Pretrained encoder integration and tool communication have passed bounded checks; their raag-recognition quality still needs evaluation. LLM explanations can misstate evidence scope even when their tool calls and citations are valid.

## Quick demo

No full evaluation is required to try the prototype. [Open the prepared MuQ demo](http://127.0.0.1:8769/?encoder=muq&recording=hf-00ac0a4488dc955f17436c3f), click **Find reference matches**, then **Investigate with Qwen**. See the [short demo guide](AI_system_v4/docs/demo.md) for the verified one-recording workflow and limits. Studio must be running locally.

## Open Studio

On the prepared project workstation:

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
.venv/bin/python3 AI_system_v4/run.py
```

Keep the terminal open and visit **http://127.0.0.1:8769**. Processing runs locally; GitHub does not host the inference service. Restart Studio after updating backend code.

1. Select a local recording, or upload audio and click **Add as query**.
2. Choose the **Encoder / reference space**.
3. Click **Prepare audio + selected encoder** and wait for completion. Prepare again after switching pretrained encoders.
4. Enter a question, optionally enable **Full coverage**, and click **Investigate with Qwen**. Full coverage scans every prepared window and measures start/middle/end passages before Qwen reasons; [coverage details and limits](AI_system_v4/docs/full_coverage.md). Investigations now have no overall time limit.
5. Inspect **Evidence, plots & references** and **Dispatch trace and raw report**. The ledger can be downloaded.

Example question, once the selected encoder's reference index is ready:

> Use the selected encoder's fitting references to investigate this recording. Compare whole-recording and chunk-level neighbours, inspect relevant acoustic evidence, and explain the likely candidates and uncertainty. Distinguish passage evidence from whole-recording evidence. Use local tools and cite the returned evidence.

For a short passage, specify the interval in the question, such as **600–660 seconds**. The Start/End fields control manual waveform, STFT, pitch and pulse tools; they do **not** enforce the LLM's investigation interval. Detailed acoustic tools accept at most 120 seconds per call.

## Encoders

| Studio choice | Representation | Classifier / references |
| --- | --- | --- |
| `D64`, `D128`, `D256`, `D512`, `D1024` | Three-block CNN trained on Sa-relative STFT images; dimension selected by the final projection | D64/D128/D256 are trained and indexed on the prepared workstation. Other dimensions have independent training scripts. |
| `culturemert` | Frozen CultureMERT-95M, native 768-D raw-audio features | Weights are provisioned; complete fitting-only reference encoding is a separate step. No supervised classifier head. |
| `muq` | Frozen MuQ, native 1,024-D raw-audio features | Weights are provisioned; complete fitting-only reference encoding is a separate step. No supervised classifier head. |
| `melodic` | Training-free 267-D pitch/movement descriptor with validity masks | Experimental fitting-only baseline, dependent on usable melody/Sa evidence. |

The trained CNN default is selected by grouped development performance; the last verified default is **D256**. Check runtime readiness for current index completion rather than assuming that provisioned weights imply a complete reference memory.

CultureMERT and MuQ use continuous mono 24-kHz audio and unpadded contexts up to five seconds, pooled into the existing 30-second chunks with 15-second stride. Chunk vectors are combined using overlap-corrected duration weights. These native encoders do not take supplied or estimated tonic as input and are not guaranteed tonic-invariant.

Each encoder has its own vector space, source/model identity and index. Geometry tools reuse IDs, timestamps and interfaces across spaces. Raw vectors from different encoders cannot be compared directly. Neighbours and cosine scores are comparative evidence, not calibrated raag probabilities. The `encoder_info` tool reports native dimensions, reference readiness and unavailable classifier heads.

## One-time pretrained reference encoding

**Do not launch a duplicate job if encoding is already running.** These commands extract frozen features and build reference indexes; they do not train the encoders. Run one at a time, after releasing Qwen's GPU memory in Studio or stopping Studio:

```bash
bash AI_system_v4/scripts/encode_culturemert.sh
bash AI_system_v4/scripts/encode_muq.sh
```

Each script builds the complete fitting-only index, then prepares selection-query features separately. Verified recording caches resume on rerun. Partial fitting coverage cannot publish a complete index. Timestamped stdout/stderr logs are under `AI_system_v4/artifacts/logs/<encoder>/`.

Read-only status commands:

```bash
.venv/bin/python3 AI_system_v4/run.py --status
.venv/bin/python3 AI_system_v4/pretrained.py status --encoder culturemert
.venv/bin/python3 AI_system_v4/pretrained.py status --encoder muq
```

The UI may show **embeddings ready; reference index pending**. Passage/recording encoding can be available while reference-dependent neighbour, trajectory-support and PCA tools remain unavailable.

## Optional CNN training

The CNNs share prepared STFT features and retain all 61 fitting concepts. Their training scripts are independent, resumable and write separate logs, checkpoints and campaign journals. Run one at a time:

```bash
bash AI_system_v4/scripts/train_d128.sh
bash AI_system_v4/scripts/train_d256.sh
bash AI_system_v4/scripts/train_d512.sh
bash AI_system_v4/scripts/train_d1024.sh
```

Completed matching releases are verified and reused. These scripts do not retrain the other dimensions. See [encoder training and investigation budgets](AI_system_v4/docs/encoder_training.md) for the recipe and output paths.

You may keep Studio open to view results or play audio during a GPU job. Release its resident Qwen first and run GPU investigations and fitting/encoding sequentially. A shared lock refuses competing GPU ownership.

## Evaluation status

The last verified saved CNN results use **28 grouped development-selection performances**, not blind tests:

| Encoder | Completed epochs | Top-1 | Top-3 |
| --- | ---: | ---: | ---: |
| D64 | 6 | 1/28 — 3.6% | 1/28 — 3.6% |
| D128 | 8 | 1/28 — 3.6% | 2/28 — 7.1% |
| D256 | 11 | 2/28 — 7.1% | 3/28 — 10.7% |

These small results do not establish a reliable improvement or deployable recognition. CultureMERT/MuQ accuracy, broad unseen-raag detection and active-learning benefit are unmeasured. Pretraining overlap with local/CompMusic material is unknown.

The pretrained integration passed **55 focused tests** and bounded real-model checks for embeddings, retrieval, trajectories, PCA, source/parent exclusion and incompatible-operation refusal. An actual Qwen/MuQ tool exchange also passed technical I/O checks, with documented free-text scope/metadata errors. See [exact build evidence](AI_system_v4/docs/pretrained_build_checks.json).

After the selected space's fitting index and selection features are complete, development controls can be run separately:

```bash
# One development case first; includes local Qwen and other available controls.
.venv/bin/python3 AI_system_v4/evaluate.py --limit 1 --space culturemert

# Full grouped selection-case controls for the chosen space.
.venv/bin/python3 AI_system_v4/evaluate.py --all --space culturemert
```

Use `--space muq` or an available CNN choice for another space. This is development evaluation, not a sealed-test command. No pretrained classifier result is fabricated when a head is unavailable.

## Data, evidence and feedback

The canonical V4 dataset is under `data/v4/`, with versioned metadata, role assignments and read-only links to the original sources. The catalogue retains 2,068 corpus assets plus 20 protected external recordings. Fitting/reference eligibility covers **1,450 assets / 332 parent groups / 61 concepts**; 136 selection assets remain separate. Native index publication requires complete fitting coverage. Do not fit or build references by recursively combining raw and linked dataset views.

Saraga/HF metadata and supplied tonic/pitch are retained with their provenance. Automatic Sa, pitch, rhythmic and section measurements are experimental evidence, not independently reviewed musical truth. Unknown artist identities remain unresolved. Two supplied textbooks and registered local web-text excerpts support actual page/line citations; structured musical rules remain unreviewed. To index additions under `data/v4/knowledge/web_text/`, run `.venv/bin/python3 AI_system_v4/run.py --update-knowledge`. Existing knowledge-agent search/source/page tools expose them immediately.

Uploads stay nonlearning queries. Corrections are **staged for review**; they do not trigger automatic retraining, reference admission or model updates. Protected evaluation material remains outside fitting and reference memory.

## Setup and documentation

A fresh clone does not include local audio, textbooks, model weights, runtime overlays, caches or trained releases. Restore the documented dataset/artifacts and use the root `.venv/bin/python3`, preserving its CUDA Torch build. On the prepared workstation, dependencies and pinned weights are already provisioned.

For another installation with those prerequisites restored:

```bash
# V4-only runtime and pinned local Qwen.
bash AI_system_v4/scripts/setup_runtime.sh

# Optional frozen encoder dependencies and pinned weights.
bash AI_system_v4/scripts/setup_pretrained.sh
```

Both pretrained encoder weight releases use **CC-BY-NC 4.0**; source-data rights and other components retain their own licences. See the model references and setup details in the guides.

- [V4 overview](AI_system_v4/README.md)
- [Implementation, architecture and parameters](AI_system_v4/docs/implementation.md)
- [CultureMERT/MuQ setup, preprocessing and tool compatibility](AI_system_v4/docs/pretrained_encoders.md)
- [CNN training, logs and Studio budgets](AI_system_v4/docs/encoder_training.md)
- [Dataset preparation](AI_system_v4/docs/dataset_preparation.json) and [music preprocessing](AI_system_v4/docs/music_preparation.md)
- [Textbook intake](AI_system_v4/docs/textbook_intake.md)
- [Development evaluation and LLM error recovery](AI_system_v4/docs/evaluation.md)
- [Pretrained integration checks](AI_system_v4/docs/pretrained_build_checks.json) and [original V4 build checks](AI_system_v4/docs/build_checks.json)

## Repository history

| Directory | Role |
| --- | --- |
| `AI_system_v4/` | Active Studio, encoders, tools, orchestration and evaluation code. |
| `AI_system_v3/` | Preserved third generation and stopped campaign; fitted checkpoints retained. |
| `AI_system_v2/` | Historical second-generation application and presentation. |
| `AI_system/` | First-generation system, shared frozen utilities and historical experiment documentation. |
| `data/` | Original sources, versioned dataset views and separate derived caches. |
| `STFT_trial/` | Unchanged historical CNN baseline. |
| `play_tmp/` | Earlier walkthroughs and run records. |

The historical V2 system achieved 11/20 top-1 and 15/20 top-3 on the previously explored external development recordings. Those results belong to V2 and are not V4 performance. Its [launch guide](AI_system_v2/README.md), [methods](AI_system_v2/docs/method.md), [results](AI_system_v2/docs/results.md) and [presentation](AI_system_v2/presentation/index.html) remain available; the V2 service uses port 8766 when explicitly launched.
