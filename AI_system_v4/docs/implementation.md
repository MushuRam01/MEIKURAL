# V4 implementation and handoff

V4 is a local musical investigation prototype. All 1,586 fitting/selection assets are prepared and D64 is trained/indexed under profile002. Its saved model scored only 1/28 on grouped development selection after six epochs/early stopping. The remaining dimensions have [independent training launchers](encoder_training.md). Source audio, V1–V3 code, saved V3 weights and protected experiment roles remain unchanged. V3 remains stopped.


Frozen CultureMERT and MuQ are integrated through a separate native-space backend; see [setup, reference encoding and compatibility](pretrained_encoders.md). D128/D256 are now also complete. Their existing numerical sources and checkpoints were preserved. New encoders use raw audio, not the CNN STFT images; their supervised classifiers are explicitly unavailable. Full native indexes remain user-launched.

## Run now

From the repository root:

```bash
# Already provisioned on this workstation. On another checkout, install only the V4 overlay and pinned VLM.
bash AI_system_v4/scripts/setup_runtime.sh

# Current data/model/knowledge capabilities; no training or feature extraction.
.venv/bin/python3 AI_system_v4/run.py --status

# Local Studio: http://127.0.0.1:8769
.venv/bin/python3 AI_system_v4/run.py

# Focused mechanical tests, including synthetic gradients; no corpus fitting.
.venv/bin/python3 AI_system_v4/run.py --self-test
```

Before training, Studio can inspect prepared audio and original book passages. Add a recording as a nonlearning query, click **Prepare audio**, then ask Qwen to investigate. Missing reference memory, CNNs and reviewed musical rules are reported explicitly. A prepared source recording can also be selected directly. Encoder choices remain labelled unavailable until their compatible checkpoint and index exist. The best development encoder becomes the default after the sweep; the selector can override it per investigation. A selection change never mixes arrays or class maps from different spaces.

## Train later

Stop Studio or use **Release Qwen GPU memory** before the campaign. The training and resident VLM use a shared lock to refuse concurrent GPU ownership.

```bash
# One resumable campaign: fitting/selection preparation, all five CNNs, indexes and numeric selection metrics.
.venv/bin/python3 -u AI_system_v4/train.py --resume

# Faster first result, with all 61 fitting concepts retained.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64
.venv/bin/python3 -u AI_system_v4/train.py --resume --ablate 64 128 256 512 1024
# Opt into the slower local Qwen check and comparative controls.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64 --full-controls
.venv/bin/python3 -u AI_system_v4/train.py --prepare-only
.venv/bin/python3 AI_system_v4/train.py --prepare-only --reuse-existing

# A separately labelled, bounded two-class mechanics campaign, never activated as a production model.
.venv/bin/python3 -u AI_system_v4/train.py --smoke

# Revisit controls separately, using identical predefined selection-parent cases for every system.
.venv/bin/python3 AI_system_v4/evaluate.py --all
.venv/bin/python3 AI_system_v4/evaluate.py --limit 1 --space D64
```

The training launcher prepares only its 1,586 fitting/selection assets (35.14 hours of audio), using four spawned CPU workers with bounded native threads. The standalone `scripts/prepare_music.py --all` still covers all 1,802 admitted development assets; other development roles are deferred by training, not reassigned. Only 1,450 assets / 332 parent groups / 61 concepts enter fitting or reference memory. The full source catalogue still contains 82 concepts across all roles. Sealed tests and the 20 handpicked external recordings do not enter fitting, reference memory or these development reports. No minimum-support filter silently reduces the class roster.

The campaign runs environment/source checks; shared music preparation; book intake; an actual two-class tiny-fit gate; the requested CNN dimensions; grouped selection; checkpoint/index creation; and a readiness report. The real local Qwen check and comparative development controls run only with `--full-controls` (or the separate evaluator); default reports explicitly record that they were deferred. It journals every completed model and every completed control case. A failed dimension is recorded and remaining dimensions continue when safe. Fix failures and rerun the same command; completed immutable releases are verified and reused. Interrupted epochs resume from the last atomic epoch checkpoint. A changed numerical recipe/source/runtime requires a new system version rather than overwriting a release. Single-dimension full training writes journals to `artifacts/campaign/<version>/D<dimension>/`; the prior D64 journal at the campaign root remains historical. `--reuse-existing` now also supports training: it skips preparation but retains source/receipt/payload/class coverage checks in the trainer. It refuses missing or corrupt required inputs rather than silently preparing a reduced subset.

**Encoding follows training.** The fixed CNN is fitted first, then every compatible fitting chunk and performance is encoded and indexed under that checkpoint. The melodic descriptor/index is training-free and can exist before CNN fitting. No CNN is initialized from MERT or another pretrained acoustic model.

## Architecture

```mermaid
flowchart TD
    A[Read-only audio + versioned roles + metadata] --> B[Full-asset Sa, zero-start windows, STFT masks, absolute pitch]
    B --> C[One shared feature cache]
    C --> D[Scratch CNN sweep: 64 / 128 / 256 / 512 / 1024]
    B --> E[267-D training-free melodic descriptor]
    D --> F[Separate checkpoint, class map, chunk/performance index per space]
    E --> F
    G[Supplied PDF + supplied text] --> H[Source/page-or-line lookup + FTS5 + review status]
    F --> I[Validated acoustic / geometry / knowledge tools]
    H --> I
    I <--> J[One local Qwen3-VL-4B, four sequential logical roles]
    J <--> K[Typed ledger, bounded dispatch, evidence and numeric verifier]
    K --> L[Studio: encoder selection, plots, playback, sources, uncertainty]
    L --> M[Staged feedback only; no automatic training or admission]
```

The encoder is the controlled architecture variable. Preprocessing, tools, knowledge and Qwen stay fixed during the sweep. They also have explicit versions/provenance: changing Sa, feature definitions or a checkpoint requires compatible new features/indexes. Different dimensions are different vector spaces; angles and coordinates cannot be compared across them.

## Encoder and fitting parameters

The network accepts `B × 1 × 240 × 1292`. Three convolution/BatchNorm/ReLU/max-pool blocks use channels 16/32/64, kernels (3,7)/(5,5)/(3,3), same convolution padding, and pooling (2,4). Invalid frames are zeroed before the network and before each temporal pool. Masked temporal averaging and adaptive frequency pooling to (12,1) produce 768 values. Dropout0.25, a linear projection to D and L2 normalization precede the D→C classifier.

| D | Parameters with C=61 |
|---|---:|
| 64 | 85,085 |
| 128 | 138,205 |
| 256 | 244,445 |
| 512 | 456,925 |
| 1024 | 881,885 |

AdamW uses lr0.001, decay0.0001, seed42, at most30 epochs, patience5 and gradient-norm clipping5. Each update accumulates eight parent-performance losses; each performance samples up to eight distributed chunks. Training forwards use four-chunk microbatches and CUDA BF16 autocast, with FP32 weights, pooling, loss and optimizer state. Selection/reference/query embeddings remain FP32. A shared, lazy 8-GiB RAM cache verifies each loaded payload and retains its compact float16 inputs. The new `meikural_v4_002` profile versions the changed BatchNorm batch statistics and numerical recipe; `configs/system_001.json` preserves the old settings. Cross-entropy is applied to the normalized duration-weighted performance embedding; chunks are not treated as independently gold-labelled raag examples. There is no contrastive objective in this first controlled sweep. Evaluation uses every usable chunk and the same pooling. Selection chooses macro recall, then top1. Singleton fitting concepts remain present with limited independent support. Optional larger/smaller D changes only the projection/head dimensions.

Every release stores the class map, exact extraction identity, admitted source/role roster and feature receipts, numerical-source hashes, Torch/CUDA build, optimizer/epoch state, selection history, parameters and metrics. Its index binds exact array rows to performance/chunk IDs and timestamps. Queries exclude the same checksum, parent and conservatively detected fingerprint-linked parents. Chromaprint screening reuses the existing audit/matching helpers and is heuristic, not certified independence. Query outputs and correction queues never become reference memory automatically.

## Local Qwen and tools

The official [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) checkpoint is pinned to `ebb281ec70b05090aa6165b016eac8ec08e71b17`, checksummed locally, and loaded offline with NF4/double quantization, BF16 compute and SDPA. Context is capped at8,192 tokens, generation at1,536 per JSON action, images at two. No QLoRA or language-model fine-tuning was performed.

The root environment's Transformers4.53.2 cannot load this VLM. `bootstrap.py` puts V4-only Transformers4.57.6, Tokenizers0.22.2, Pydantic2.12.5 and matching Torchvision0.24.0+cu126 ahead of the existing environment. These files live in ignored `artifacts/runtime/`; root CUDA Torch2.9.0+cu126 and earlier systems' installed packages remain untouched. The historical V2 control runs in a clean native subprocess, checks its own original feature protocol/weights and writes new caches only under V4.

All70 P0 entries from the guide have typed allowlists and real computation/lookups or data-dependent unavailability. P1 entries are not advertised. Missing reviewed pakad/taal/swara rules are unavailable knowledge, not fabricated implementations. Named roles remain hypotheses; HPSS, onset peaks, stable notes, repetitions and change points are explicitly proxies. Neighbours use original-space vectors; PCA fits only complete compatible fitting references and is visualization only. Continuous-run DTW preserves missing data and reports coverage.

One physical VLM serves master, acoustic, knowledge and geometry roles sequentially. Specialists cannot delegate or finalise. Role-specific prompts, actual action/result history, duplicate-call/task refusal and bounded context excerpts prevent uncontrolled loops. Generation stops at the first complete JSON action. Python rejects unknown fields/tools and permits at most eight repair attempts and sixteen calls per specialist task. Overall wall-time, tool-count and dispatch-count limits are now unlimited (`null`); optional finite configured limits remain supported. Generation receives no deadline in unlimited mode. Duplicate calls/tasks and invalid actions remain guarded. Detailed plots/DTW intervals are capped at120 seconds. Long unprepared audio must be explicitly prepared outside the bounded investigation.

Final verification permits correctly rounded, explicitly named voiced-proxy coverage percentages only from cited successful pitch-contour measurements. It still rejects uncalibrated identity-confidence percentages. Numeric timestamp intervals retain positive endpoints rather than treating their hyphen as a negative sign. These checks validate numeric support, not semantic entailment or musical truth; [the saved-run replay receipt](measurement_budget_fix_002.json) records the narrow recovery scope.

Only Python issues evidence IDs. Specialist factual summaries require their own role's actual tool evidence. Final reports validate cited IDs and supported numeric values; source/artifact links are checksum checked. This checks provenance and arithmetic, not musical truth or free-text entailment. The system only emits tentative, insufficient-evidence or unavailable identity status; it has no calibrated universal unknown/acceptance claim.

## Knowledge and interface

Clarke's PDF is page-indexed with original source preserved; the supplied Raga Guide text is indexed with exact line ranges. Text line blocks are never represented as PDF pages. Source pointers for initial raag entries are unreviewed and are not structured musical rules. No notation was invented, no missing books downloaded and no musical interpretation promoted to gold. OCR/visual/notation review and structured rule review remain human work.

Studio binds127.0.0.1:8769, validates host/CSRF tokens, processes one job at a time, accepts bounded uploads and serves only registered sources/artifacts. Uploaded audio gets a neutral ID, source checksum, query-only role and conservative duplicate screening. It can be prepared and investigated without entering fitting. The UI supports encoder choice, actual tool progress/dispatch traces, audio and reference playback, measured plots, book links, ledger export and reversible staged labels. No arbitrary generated Python, filesystem tool, network tool or automatic learning is exposed.

## Verification and limitations

Exact evidence is in `build_checks.json`. Focused tests cover the CNN's masks/gradients/reload, duration pooling, source/space mismatch rejection, index round trips and parent exclusion, malformed actions, role/citation boundaries, immutable artifacts, line citations, duplicate screening, local HTTP/CSRF/range playback and real cached acoustic tools. Synthetic fixture weights never become Studio encoders. A real local Qwen investigation and an actual image-tensor forward were checked separately from fixtures. Desktop/mobile Chrome rendered the UI and completed a live measured-waveform job.

The original software build did not launch full extraction/fitting. Subsequently the user completed all fitting/selection preparation, the tiny-fit gate, D64 fitting and its complete fitting-only index. The four other dimensions and comparative development evaluation have not run. Full-volume failures may still require small corrections. D64 grouped development top1 is 1/28; blind recognition, unseen-raag behavior, active-learning improvement and musical correctness of explanations remain unmeasured. HF artist/offset uncertainty and sparse development support remain. Reviewed rules, source notation/OCR review and feedback consolidation are not supplied by software tests.

Full coverage is an explicit opt-in Studio mode: Python calls whole-recording retrieval, scans every prepared window chronologically with the selected-space trajectory tool, and measures start/middle/end passages before Qwen runs. The ledger and UI separately report embedding coverage, acoustic intervals, failed tools and gaps. This is broad evidence collection, not exhaustive acoustic inspection or verified musical understanding. See [full_coverage.md](full_coverage.md).

Studio and CLI share the editable default task in prompts/default_question.txt. It asks all three specialists for role-scoped assessments, source-backed distinctions between candidate raags and targeted acoustic follow-up. It is a default instruction, not a controller-enforced mandatory knowledge pass. User-supplied questions still override it; no numerical encoder protocol or model weight changes.
