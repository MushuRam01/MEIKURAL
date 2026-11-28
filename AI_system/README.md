# MEIKURAL AI system

Local research prototype: raw audio → trained raag candidates + reference passages + experimental musical evidence → timeline/abstention → reviewed, versioned learning.

**Current measured recognition is weak.** On 20 handpicked performances the strict model's leading candidate is correct for 6/20, combined for 4/20. The strict profile lacks adequate calibration support; the combined profile abstains on all 20 (19 unmatched, one insufficiently validated class). This is a working experimental system, not a validated Bollywood/unknown-raag recogniser.

## Start the app

From the repository root:

```bash
source .venv/bin/activate
python3 AI_system/run.py serve
```

Open **[the frontend at http://127.0.0.1:8765](http://127.0.0.1:8765)**. In **Analyse audio**, choose a file and click **Analyse audio**; a local-path option is also available. Enable melody analysis for the experimental pitch/Sa/phrase branch; it takes additional CPU time. **Saved analyses** reopens results without rerunning inference. **Review & learning** stages corrections for the selected analysis; learning starts **off** and updates require explicit authorisation. These views also support keyboard tab navigation. The server must remain running; this is a local app, not a GitHub-hosted website.

The current built models/features are local ignored artifacts, not shipped in Git. On a fresh checkout, prepare the original data view and pinned MERT snapshot using [stage 1](docs/stage1.md) before building the current system. Preserve the original raw trees behind the symlinks.

## Install, build and evaluate

```bash
python3 -m pip install -r requirements.txt
python3 -m pip check
python3 -m pytest -q AI_system/tests
python3 AI_system/run.py build --all
python3 AI_system/run.py status
```

`build --all` prepares designated OOD calibration features, imports training annotations, runs the bounded phrase pilot, fits/reuses both supervised profiles, calibrates and evaluates the fixed handpicked set. It reuses compatible completed work and refuses incompatible frozen output; it does not rerun encoder training or open final/OOD tests. A sequential install/test/build launcher is available:

```bash
bash AI_system/scripts/run_system.sh
```

An existing cache/model is verified before reuse. Do not launch simultaneous feature writers. `system.json` is the single active application configuration; its references identify immutable historical preprocessing/retrieval settings. For training/model changes choose a new `version` and `output_root`. UI/melody settings do not silently alter a saved head's fitted weights.

## Individual commands

```bash
python3 AI_system/run.py train --all --experiment combined
python3 AI_system/run.py evaluate --all --experiment combined
python3 AI_system/run.py analyse --audio /path/to/performance.mp3
python3 AI_system/run.py analyse --audio /path/to/performance.mp3 --melody
python3 AI_system/run.py annotations
python3 AI_system/run.py phrase-pilot --limit 8
python3 AI_system/run.py validate-melody --manifest /path/to/independent_reference.json
```

Use `--config /path/to/settings.json` **before** the subcommand for another version/profile. The wrapper sets its own import path; no PYTHONPATH/editable install is required. CUDA is selected when available; explicit `device: "cpu"` also works for raw inference. A different actual encoder device/precision/package protocol is disclosed and cannot be silently admitted into the training memory.

## What the interface does

- Playback, complete candidate ranking, interval decisions, score/contour plots and JSON exports.
- Retrieved training passages with playback and timestamps; same known checksum/parent exclusions.
- Experimental recording-level Sa consensus, absolute/relative pitch and source-annotated contour comparisons. Failed/no-peak contexts and missing contours remain failures.
- Learning toggle, staged label/Sa/feature/unsure feedback, explicit consolidation, development regression checks, recalibration, version activation and rollback/withdrawal.
- A visible annotation review queue and diverse review suggestions for eligible unregistered observations.

A consolidation action accepts **raag-label feedback only**. Sa/feature/unsure notes remain review records, not automatically verified gold or model updates. Known evaluation/calibration/quarantined material is blocked. New recordings undergo a conservative excerpt fingerprint screen, which is heuristic and not proof of independence. New classes remain provisional with no inherited calibration support.

The app binds only to loopback and uses a local request token. It is not a public deployment/authentication service. Heavy work runs in one background worker; runtime errors are shown rather than silently falling back or learning from failed inputs.

## Code and documentation

```text
configs/system.json       active application settings
run.py                    standard python3 entry point
src/ragsense/
  audio/                  shared streaming decode + bounded interval reads
  encoders/ features/     frozen MERT and content-addressed cache
  models/                 balanced fitting, portable heads, calibration
  music/                  annotation import, melody/Sa, phrase DTW, review validation
  inference/              raw-audio engine, timeline and plots
  feedback/               admission, acquisition, SQLite staging/releases/rollback
  ui/                     local Flask app and plain HTML/JS interface
  retrieval/ evaluation/  frozen baseline plus current model assessment
```

[Implementation, mathematics and limitations](docs/system.md) · [Target architecture](architechture/16_target_ai_architecture.md) · [Implementation run](architechture/17_system_implementation.md)
