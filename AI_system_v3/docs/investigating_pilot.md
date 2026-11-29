# Investigating the all-concept pilot

> Historical context. Use [the profile 003 master guide](master_003.md) for current commands. Old pilot weights/diagnostics were cleaned after preserving their outcome; the optional helper needs an existing compatible release.

Run from the repository root. Preserve the completed pilot as a baseline; do not overwrite its weights or change its configuration to investigate it.

```bash
# Read existing reports and probe six cached contexts without fitting.
.venv/bin/python3 AI_system_v3/scripts/investigate_pilot.py
```

The command prints the location of a new `report.json` and `predictions.csv` under `AI_system_v3/artifacts/diagnostics/raag_v3_002_pilot_all_known/`. Open the CSV to compare each development group's true label, leading prediction and top three candidates. The JSON contains training history, saved development metrics, feature variation, fusion weights, parameter changes and representation similarities. No dependency installation or feature extraction is needed after the completed pilot.

The default probe runs on CPU; it does not replace the saved CUDA whole-performance evaluations. It samples one context from one asset for each of three fitting and three selection labels. Its geometry is diagnostic, not an accuracy benchmark. Group/checksum overlap checks are limited checks, not exhaustive leakage certification.

## Observed completed-pilot results

The first read-only report is `artifacts/diagnostics/raag_v3_002_pilot_all_known/1795948890104104635/report.json`.

- Selection top-1: 0/28; top-3: 1/28. Predictions: Mishra piloo 25 times and Kalavati three times. No failed evaluation groups.
- Calibration-fit top-1 and top-3: 0/10. All evaluated truth IDs are in the 61-class fitting roster.
- The frozen-MERT prototype control also scored 0/28 top-1. This control is weak on the current development set too.
- Three epochs produced approximately 34 optimizer updates. All selection scores tied at zero, so the saved best checkpoint is epoch one. Checked weights differ from their seeded initialization.
- On the same six sampled contexts, mean pairwise cosine similarity was 0.6435 for raw MERT means, 0.9846 for the fresh hierarchy, and 0.9998 for the trained hierarchy. Similarity approaching one means outputs point in almost the same direction. Raw features are varied; the hierarchy introduces a strong shared direction, and training further reduces variation. The vector spaces have different dimensions, so these values are diagnostic comparisons rather than comparable recognition scores.
- Modality embedding norms are approximately 20, while post-stem norms are approximately 8–9 for acoustic and 1–2 for melody/rhythm. This suggests a scale imbalance worth testing; it does not establish the sole cause of the failed validation.

## Next check: can the model memorise four fitting examples?

```bash
# Temporary two-class model; four examples from four fitting parents only.
.venv/bin/python3 AI_system_v3/scripts/investigate_pilot.py --overfit-steps 100 --device cuda
```

This optional check creates a fresh model, disables dropout, and uses classification loss alone. It prints loss and fitting accuracy every ten updates and records the curve in another diagnostic report. It never saves or activates weights. It uses no selection, calibration, handpicked or sealed evaluation examples for updates. It is a deliberately simpler objective than production training.

If it reaches 100% fitting accuracy, basic memorisation works; then isolate fusion scaling, class weighting, contrastive learning and training length in separately versioned experiments. If it cannot memorise these examples, first inspect the forward/gradient path, masks, feature-label alignment and signal scaling. Failure after 100 steps is a prompt for diagnosis, not proof of a specific bug. Success is not evidence of generalisation or active-learning benefit.

The real four-example check has not yet been run. The helper's geometry checks and fitting-only access were tested with small fixtures. Diagnose this baseline before launching the full multi-seed campaign.
