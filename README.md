# MEIKURAL

**V3 master campaign is prepared:** [V3 guide](AI_system_v3/README.md) · [Master training and local LLM](AI_system_v3/docs/master_003.md). Run `bash AI_system_v3/scripts/master.sh`; after completion, `bash AI_system_v3/scripts/studio.sh` opens the interface with local Qwen at **http://127.0.0.1:8767**. The full campaign remains user-launched; bounded verification is not benchmark accuracy. The trained demonstration below remains V2.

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

- `AI_system_v2/`: active second-generation implementation, tests, presentation and documentation.
- `AI_system/`: preserved first-generation system and shared immutable data/encoder utilities.
- `data/`: source recordings and coherent read-only dataset view.
- `STFT_trial/`: historical CNN experiments.
- `play_tmp/`: previous walkthroughs and run records.
