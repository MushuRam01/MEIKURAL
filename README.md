# MEIKURAL

**Current build: [V4](AI_system_v4/README.md).** Local Qwen3-VL investigation, small scratch CNNs and an encoder-selectable interface. D64 is trained/indexed; development recognition remains poor. CNNs have [separate training launchers](AI_system_v4/docs/encoder_training.md); frozen [CultureMERT/MuQ backends](AI_system_v4/docs/pretrained_encoders.md) are integrated with explicit reference-encoding scripts.

```bash
# Interface now: http://127.0.0.1:8769
.venv/bin/python3 AI_system_v4/run.py

# Recommended first run: D64, all 61 fitting concepts, shared preprocessing and its index.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64
```

[Architecture, parameters and handoff](AI_system_v4/docs/implementation.md) · [Build checks](AI_system_v4/docs/build_checks.json). V3 is stopped; its completed checkpoints are preserved. The measured demonstration below is historical V2, not a V4 result.

## Historical V2 demonstration

**[Open Raag Studio v2 → http://127.0.0.1:8766](http://127.0.0.1:8766)**

A local workspace for raag candidates, pitch and movement evidence, playable reference passages and reviewed model updates.

## Run for a presentation

On the prepared project workstation:

```bash
cd /home/mushu-cislab/GitHub/MEIKURAL
source .venv/bin/activate
python3 AI_system_v2/run.py serve
```

Keep the terminal running. Open **http://127.0.0.1:8766** for the interface or **http://127.0.0.1:8766/presentation** for the slideshow. These links run locally; GitHub does not host the inference service.

Start with **Saved performances** for an immediate demonstration. Upload new audio under **Listen**, inspect its evidence, and use **Learning** for staged corrections and explicitly authorised model releases. Learning is off initially; protected evaluation recordings cannot become training data through the interface.

## Measured capability

The v2 base model’s leading candidate is correct on **11/20 external development performances (55%)**, with the correct raag in its top three on **15/20 (75%)**. The earlier combined baseline scored 4/20 top-1. V2 is stronger, but general reliability, film-song recognition and universal unknown detection have not been established. Scores remain comparative; the interface exposes uncertainty and limitations.

## Setup and documentation

[**V2 launch/build guide**](AI_system_v2/README.md) · [Methods and mathematics](AI_system_v2/docs/method.md) · [Measured results](AI_system_v2/docs/results.md) · [Browser slideshow](AI_system_v2/presentation/index.html)

A fresh clone also needs the local corpus, pinned encoder, shared protected inventory and generated artifacts. Installing requirements alone does not supply these. The [v2 guide](AI_system_v2/README.md#reproduce-the-build) gives the prerequisite links and ordered commands. Models, audio, caches and feedback remain excluded from Git.

- `AI_system_v4/`: current build; full dataset preparation/training remains user-launched.
- `AI_system_v3/`: preserved third-generation code and stopped campaign.
- `AI_system_v2/`: preserved second-generation implementation, tests, presentation and documentation.
- `AI_system/`: preserved first-generation system and shared immutable data/encoder utilities.
- `data/`: source recordings and coherent read-only dataset view.
- `STFT_trial/`: historical CNN experiments.
- `play_tmp/`: previous walkthroughs and run records.
