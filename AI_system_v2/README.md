# MEIKURAL v2 — Raag Studio

**[Open the workspace](http://127.0.0.1:8766)** · **[Open the slideshow](http://127.0.0.1:8766/presentation)**

A new task-trained musical representation, raw-audio inference, inspectable model evidence and opt-in versioned learning. The earlier `AI_system/` and historical CNN experiments are preserved.

## Present it now

On this prepared workstation, from the repository root:

```bash
source .venv/bin/activate
python3 AI_system_v2/run.py serve
```

Open **http://127.0.0.1:8766** and keep the terminal running. Port 8765 belongs to the earlier system.

1. **Saved performances:** open an existing analysis for immediate playback, score timelines, pitch occupancy, feature ablations and reference passages.
2. **Listen:** choose an MP3/WAV/FLAC/M4A or enter a local path, then click **Analyse performance**. First analysis of a long recording takes time; verified features are reused thereafter.
3. **Learning:** enable review, select an analysed performance, supply reviewer/label/interval and stage a correction. Select the correction and explicitly authorise a candidate release. Protected evaluation matches are refused. A new concept must be explicitly named and stays provisional.
4. **Present:** open the slideshow; use arrow keys, Page Up/Down, Home/End or the on-screen buttons. Print/PDF is available through the browser.

## What the completed experiment actually establishes

| Measurement | Result |
|---|---:|
| Candidate classes | 61 |
| Training duplicate/parent groups | 332 |
| Model-selection groups | 28 |
| Separate calibration groups | 29 |
| Selected model | Pitch-only MLP, 227,133 parameters |
| Selection top-1 before temperature | 19/28 (67.9%) |
| Selection top-1 after window-score temperature | 18/28 (64.3%) |
| Calibration top-1 | 15/29 (51.7%) |
| External performance top-1 | **11/20 (55%)** |
| External performance top-3 | **15/20 (75%)** |
| External usable windows / failed windows | 2,567 / 0 |

The earlier combined system scored 4/20 top-1 on these same external development performances. This is a substantial measured improvement, **not proof of a generally reliable recogniser**. External data was previously explored; no pristine blind test or performer-independent HF benchmark is claimed. Calibration is sparse; the system shows candidates and unresolved evidence rather than asserting verified identities. Results refer to the frozen base release, not to later feedback-trained releases.

## Reproduce the build

The current workstation already has the shared corpus, corrected protected-role snapshot, pinned encoder and completed caches. From the root:

```bash
source .venv/bin/activate
python3 -m pip install -r AI_system_v2/requirements.txt
python3 -m pip check
python3 AI_system_v2/run.py audit
python3 AI_system_v2/run.py prepare --all
python3 AI_system_v2/run.py train
python3 AI_system_v2/run.py evaluate
python3 -m pytest -q AI_system_v2/tests AI_system/tests
python3 AI_system_v2/scripts/verify.py
python3 AI_system_v2/run.py serve
```

For a bounded preparation check use `prepare --limit 2`. Training refuses a limited/incomplete preparation. Completed model/evaluation runs are immutable; choose a new `version` and `artifact_root` before changing an experiment. The numerical pitch-boundary correction and verified acoustic-cache rederivation are recorded in [the build report](docs/results.md); rerunning raw preparation with the final extractor produces the same numerical representation.

**Fresh checkout:** Git contains code/docs/slides, not copyrighted recordings, downloaded weights, generated features, reference payloads or user feedback. Reconstruct the shared upstream inventory/cache according to [stage 1](../AI_system/docs/stage1.md) and [the protected retrieval run](../AI_system/docs/full_retrieval_run.md) first. V2 references those read-only artifacts in place, avoiding duplicated corpora. The root `.venv` and installed CUDA Torch build are reused. CPU-only environments can set `device: "cpu"`; CUDA training was verified on the RTX 4070. Pitch extraction runs on CPU; the small deployed pitch head uses portable CPU inference. The pretrained fusion control uses GPU when encoding new audio, but was not selected.

## Configuration and evidence

- [`configs/system.json`](configs/system.json): audio, feature, model, device, learning and port settings.
- [`architechture/01_build_decisions.md`](architechture/01_build_decisions.md): frozen plan, data roles and decisions.
- [`docs/method.md`](docs/method.md): mathematics, exact dimensions, learning/release contracts and limitations.
- [`docs/results.md`](docs/results.md): measured outputs, verification and provenance.
- [`presentation/index.html`](presentation/index.html): local, editable browser slideshow.

No LLM is used to guess a raag or invent a musical explanation. The classifier is learned; the surrounding system measures uncertainty, retrieves examples, requests reviews and applies checked updates. Independent pitch/Sa review, wider performer coverage, new-domain validation and measured active-learning sample efficiency remain research requirements.
