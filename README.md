# MEIKURAL

A local workspace for exploring raag candidates, listening to reference passages and reviewing the evidence behind a prediction.

**[Open the frontend → http://127.0.0.1:8765](http://127.0.0.1:8765)**

Start the server first. The link opens the app on your own computer; GitHub does not host the running system.

## Launch the frontend

On the prepared project workstation, run from the repository root:

```bash
source .venv/bin/activate
python3 AI_system/run.py serve
```

Keep the terminal running, then open **http://127.0.0.1:8765**.

1. **Analyse audio:** choose an audio file, click **Analyse audio**, and inspect candidate scores, the timeline and playable references. Enable experimental melody/Sa analysis when needed.
2. **Saved analyses:** reopen earlier results without running inference again.
3. **Review & learning:** stage corrections for an open analysis. Learning starts off; model updates require explicit consolidation and must pass admission and regression checks.

Audio and results stay on the local workstation. The server binds to loopback; this is not a public multi-user service.

## First-time setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip check
```

**A fresh checkout also needs the data and model artifacts.** Recordings, downloaded encoder weights, feature caches, reference indexes and trained models are excluded from Git. Follow the [dataset/encoder setup](AI_system/docs/stage1.md), [reference pipeline](AI_system/docs/full_retrieval_run.md) and [system build guide](AI_system/README.md) before launching a new installation. Installing requirements alone does not create these artifacts. The pinned requirements preserve the CUDA Torch build used by this project.

## Current capability

The frontend exposes a working research prototype, with comparative scores and explicit abstentions. Recognition remains weak: the leading candidate matched 6/20 external performances for the strict profile and 4/20 for the combined profile. Neither profile accepted a whole-performance decision on those recordings. Experimental pitch/phrase evidence and unknown rejection need further validation; this is not a validated general-purpose raag recogniser.

[System guide and commands](AI_system/README.md) · [Implementation and mathematics](AI_system/docs/system.md) · [Target architecture](AI_system/architechture/16_target_ai_architecture.md)

- `AI_system/`: active code, configuration, tests and documentation.
- `data/`: local source recordings and the coherent dataset view.
- `STFT_trial/`: preserved historical CNN experiments.
- `play_tmp/`: walkthroughs and execution records.
