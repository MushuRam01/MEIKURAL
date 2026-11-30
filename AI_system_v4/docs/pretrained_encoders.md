# CultureMERT and MuQ backend

The backend now supports frozen **CultureMERT** and **MuQ** alongside the existing CNN and melodic spaces. Both pinned models and their optional runtime packages have been downloaded and verified on this workstation. No encoder fine-tuning or supervised head is added. Existing CNN checkpoints and their four numerical source files remain unchanged.

**Software integration is complete. The user subsequently completed both full fitting indexes and selection-query encoding jobs.** The no-full-extraction statements in the original build verification describe that build pass. The bounded two-reference verification indexes are isolated mechanics fixtures, never production memory. On another installation, run the two encoding scripts below before full-corpus native retrieval. These are frozen feature/index jobs, not training or new software work.

## One-time reference encoding

Wait for any Studio job to finish and click **Release Qwen GPU memory**, or stop Studio. Run one encoder script at a time:

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
# Already provisioned here. Use on a new checkout after restoring existing V4 dependencies/data.
bash AI_system_v4/scripts/setup_pretrained.sh

# Complete fitting-only references, then prepare separate development-selection query features.
bash AI_system_v4/scripts/encode_culturemert.sh
bash AI_system_v4/scripts/encode_muq.sh
```

Each script writes a timestamped stdout/stderr log under `AI_system_v4/artifacts/logs/<encoder>/`, propagates failures, and resumes verified completed recording caches. It indexes exactly the admitted **1,450 fitting assets / 332 parents / 61 concepts**, then prepares **136 selection assets** without admitting them to references. Sealed, quarantined and unlabelled sources are refused by ordinary preparation. External recordings are not processed by these scripts. Partial feature coverage cannot publish a complete index. Source files, protected roles, existing STFT caches and earlier model releases remain unchanged.

For status or an explicitly selected recording:

```bash
.venv/bin/python3 AI_system_v4/pretrained.py status --encoder culturemert
.venv/bin/python3 AI_system_v4/pretrained.py status --encoder muq
.venv/bin/python3 AI_system_v4/pretrained.py prepare --encoder culturemert --performance-id RECORDING_ID
```

## Studio

Restart Studio after updating the code, then open `http://127.0.0.1:8769`:

```bash
.venv/bin/python3 AI_system_v4/run.py
```

Choose **culturemert** or **muq** under Encoder / reference space. Select/upload audio and click **Prepare audio + selected encoder** before investigating. Preparing after switching pretrained encoders ensures that encoder's query vectors exist; it does not add queries to learning/reference memory. Existing acoustic preparation is also retained for pitch, STFT and related tools.

An encoder may say **embeddings ready; reference index pending** when weights are provisioned but full fitting references are not encoded. Passage/song embeddings are available; neighbour, trajectory-support, region and reference-PCA tools require the full index. Long recordings need explicit preparation before whole-recording investigation; the LLM cannot silently trigger full long-file encoding. Explicit passages remain bounded to120 seconds, with at least one real second for native encoding.

Example question after the reference index is complete:

> Use encoder_info for the selected encoder. Compare this recording with its fitting references, then inspect relevant chunk neighbours and its trajectory. Distinguish whole-recording evidence from passage evidence. Explain uncertainty; do not request a supervised classifier for a frozen pretrained encoder.

The existing Start/End boxes still control manual tools only. Put the intended passage range in the investigation question. Native encoding does not use estimated or supplied Sa; it is not guaranteed tonic-invariant.

## Encoders and preprocessing

| Property | CultureMERT | MuQ |
| --- | --- | --- |
| Model | [ntua-slp/CultureMERT-95M](https://huggingface.co/ntua-slp/CultureMERT-95M) | [OpenMuQ/MuQ-large-msd-iter](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) |
| Pinned revision | `ccf7140a8531cb6d48e6f12b947f235c6cc1bab6` | `0562a57814f6f8bbd9fdea0a25921a2fce1a841a` |
| Native dimension | 768 | 1,024 |
| Input | Raw mono24-kHz audio | Raw mono24-kHz audio |
| Inference | Frozen CUDA FP32, exact checkpoint loading | Frozen CUDA FP32, strict checkpoint loading |
| Weights licence | CC-BY-NC4.0 | CC-BY-NC4.0 |

Settings are in `configs/pretrained.json`; optional packages are pinned in `pretrained.requirements.txt` and installed with `--no-deps` in the existing ignored V4 runtime overlay. Shared Torch2.9.0+cu126, audio dependencies and earlier systems are preserved. Normal inference is offline; model downloading is an explicit setup action. Weight manifests validate file checksums and revisions before loading.

```mermaid
flowchart LR
    A[Read-only recording] --> B[Continuous arithmetic-mean mono decode at24kHz]
    B --> C[Existing chronological30s /15s-stride chunks]
    C --> D[Unpadded contexts at most5s]
    D --> E[Frozen CultureMERT or MuQ]
    E --> F[Frame mean then duration-weighted context mean and L2]
    F --> G[Native chunk vectors]
    G --> H[Overlap-duration-weighted unit-chunk mean and L2]
    H --> I[Available-recording vector]
    G --> J[Separate fitting-only index]
    I --> J
    J --> K[Shared geometry tools and Qwen]
```

The decoder runs continuously, not separately resampled per chunk. Contexts partition each actual chunk evenly so no tiny padded tail or zero padding enters either encoder. Only real output frames are pooled. Repeated identical five-second spans within an available recording are reused during extraction. No source tonic, pitch, filename label or musical annotation enters these encoder inputs. Chronological chunk IDs, intervals, valid seconds and overlap weights are retained. HF excerpts remain separate available assets; their parent-video grouping does not invent missing chronology.

Features and indexes live in ignored `artifacts/pretrained/<choice>/<protocol>/`. Protocols bind settings, model snapshots, relevant code, runtime packages, dataset identity and decoder. Recording identities additionally bind source checksums and exact chunk metadata. Atomic arrays, checksummed receipts and completion markers guard reuse. Full indexes validate fitting rosters, exact coverage, vector dimensions/norms, chunk parents and intervals. Changed protocols produce new namespaces; no silent mixing with old features or other encoders.

## Tool compatibility

The same tool names and ID/interval conventions apply. The new `encoder_info(space)` tool reports the selected model, dimensions, context, index readiness and unsupported classifier capability. It is also available to Qwen's geometry specialist.

| Tools | Native encoder behavior |
| --- | --- |
| `get_embedding`, `encode_passage`, `resolve_embedding`, `compare_embeddings` | Native vectors and original-space distances; cross-space vector comparisons are refused. |
| `nearest_performances`, `nearest_chunks` | Same fitting-source/parent/duplicate exclusions and comparative cosine scores; full native index required. |
| `trajectory`, `find_changes`, `embedding_health`, regions, reference PCA, coordinate plots | Shared implementation; reference-dependent operations require the native index. |
| `classification_baseline` | Explicitly unavailable for CultureMERT/MuQ; no supervised head was fitted. Existing CNN and historical V2 controls are preserved. |
| Acoustic and knowledge tools | Remain independent; their own preparation/review requirements still apply. Native vectors do not replace pitch contours or textbook evidence. |

Vectors from different encoders are not interchangeable, even if dimensions match. Their cosine values are not calibrated raag probabilities or scores directly comparable across spaces. Coordinates are not named musical notes. Within each five-second context, time pooling loses frame order; the30-second trajectory preserves chronological chunk order, not full phrase grammar. No universal unseen-raag detection or active-learning benefit is established.

## Checks and remaining evaluation

**55 focused tests passed in4.95s**, including unpadded/duration pooling, complete/partial index publication, source/payload tampering, protected role refusal, source-parent exclusion, cross-space refusal, long-recording preparation guards and shell exit/log behavior. Ruff, Python compilation, shell syntax, JavaScript syntax and diff whitespace checks passed.

Real GPU checks used two existing20-second fitting recordings in a separate mechanics-only fixture: both encoders produced native vectors; embedding/passage, neighbour, trajectory, embedding-health, PCA and coordinate-plot tools succeeded; classifiers returned unavailable. Own-source neighbours were excluded and all original D64/D128/D256 release identities still loaded. Peak Torch allocation for the bounded tool checks was493.06MiB for CultureMERT and1,387.13MiB for MuQ, not a general memory guarantee.

An actual Studio API test with pinned local Qwen and MuQ made three genuine tools calls in35.70s: capability lookup, five-second passage encoding and performance retrieval. It used the same small reference fixture; a real MuQ forward ran while Qwen owned the GPU. Peak Torch allocation was4,232.23MiB. Tool calls/citations passed, **but free-text grounding still had errors**: the response conflated whole-performance retrieval with the separately encoded passage and incorrectly claimed parent-group metadata was absent. Numeric/ID verification is not semantic entailment. These are evaluation targets, not evidence of reliable musical reasoning.

No production full index, full selection evaluation, external/blind test, native classifier training or fine-tuning was run in this integration. Pretraining overlap with the local/CompMusic corpora is unknown; do not claim pristine independence. Recognition quality, musical correctness and long-recording throughput remain to be evaluated. Exact technical evidence and semantic findings are in [pretrained_build_checks.json](pretrained_build_checks.json).


For current evaluation commands, cache identities and recovery from malformed/interactive LLM outputs, see [development evaluation](evaluation.md).
