# Faster V4 training — profile 002

At the optimization pass, the interrupted run was still preparing audio and no V4 CNN checkpoints existed. Its main bottleneck was serial global-Sa and pitch extraction. The user subsequently completed fitting/selection preparation and D64. Current status, increased Studio budgets and independent remaining-encoder launchers are documented in [encoder training](encoder_training.md). The timing and cleanup results below describe the original optimization pass.

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
# Recommended first result: all 61 concepts, D64 only; complete preparation, tiny-fit gate, training, index and numeric selection metrics.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64

# Optional later sweep: reuse completed D64 and train the other four dimensions.
.venv/bin/python3 -u AI_system_v4/train.py --resume

# Optional later: also run local Qwen and comparative development controls.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64 --full-controls
```

Stop Studio or release its Qwen GPU ownership before training. No additional dependency installation is needed on this workstation. Leave source symlinks and raw data in place.

## Changes and their limits

| Change | Effect |
| --- | --- |
| Four spawned recording workers, each with one BLAS thread; longest recordings scheduled first | Removes the serial recording bottleneck without changing the Sa/pitch/STFT extraction code or cache protocol. This is not a measured fourfold speedup. Worker progress is interleaved; the parent alone updates the registry/journal. Standalone preparation accepts `--workers 1` through `4`. |
| Prepare only `fit` and `selection` in the training launcher | 1,586 assets / 35.14 audio hours instead of all 1,802 development assets. All 1,450 fitting assets / 332 parents / 61 concepts remain. Other roles retain their original status. Standalone `prepare_music.py --all` remains available. |
| Four-chunk CNN batches and CUDA BF16 forward | Uses the GPU more efficiently. Weights, duration-weighted pooling, performance CE loss and AdamW state stay FP32; finite-gradient checks and clipping remain. Selection, fitting-index creation and query inference stay FP32. |
| Shared 8-GiB lazy RAM feature cache | Avoids repeated compressed-NPZ reads/decompression across epochs/dimensions/indexing. Payload checksums, input/mask checks and immutable cached arrays remain; data above the cap are loaded without retention. No test/unknown data enter this cache through training. |
| D64-first command | Trains one useful encoder before spending time on the other four. This reduces architecture experiments, not the class roster or training parents. It does not promise fivefold end-to-end speed because shared preprocessing still runs once. |
| Local-VLM controls opt-in | Default training ends after numeric selection, model/index publication and readiness. Language-model checks/comparative investigations are explicitly deferred; local Qwen and all tools remain available in Studio and the separate evaluator. |

The loss is unchanged: eight parent-performance losses per optimizer update, up to eight distributed chunks per parent, overlap-duration weighting, no independent chunk-label loss. AdamW lr0.001/decay0.0001, seed42, maximum30 epochs and patience5 remain. Early stopping uses grouped selection, not external data. Every usable chunk still participates in selection/index/query aggregation.

`meikural_v4_002` is a **new numeric recipe**: batching changes BatchNorm training statistics and BF16 changes rounding. It cannot resume 001 optimizer checkpoints. The original configuration is retained at `configs/system_001.json`; there were no old V4 CNN checkpoints to migrate. Accuracy equivalence is not claimed.

## Verification and cleanup

The bounded RTX4070 check used eight already-prepared fitting chunks, a temporary D64/61-output model, one warm-up plus three timed optimizer steps per recipe, and saved no fitted weights. [Exact measurements](training_efficiency_002.json): FP32/single-chunk 21.92ms per step and 698.61MiB peak allocation; BF16/four-chunk 18.77ms and 390.32MiB. This is about **1.17× step throughput and 44% lower allocated memory** for this fixture; it excludes initial feature loading, CPU extraction and full performance/epoch overhead. It is not an end-to-end ETA or an accuracy result.

Four-worker verification reused all four current completed recordings, with 177 ready chunks and no failures. [Cleanup receipt](cleanup_002.json) records deletion of the old preparation-only campaign, superseded smoke feature namespace and one incomplete tonic-only recording directory (31,741,287 bytes). Four current completed feature receipts and their payloads were retained and verified. Current preparation status was rebuilt from those valid receipts; the old `running` state is gone. New outputs use `artifacts/models/meikural_v4_002/` and `artifacts/campaign/meikural_v4_002/`.

All raw data, V1–V3, stopped V3 checkpoints, books, VLM weights/runtime and any queries/feedback were preserved. Full preparation, the real tiny-fit gate, full epochs, full indexes and comparative controls have not run as part of this optimization. Total runtime, recognition quality and full-volume robustness remain unmeasured; CPU preprocessing can still be the longest stage. No full training was started.
