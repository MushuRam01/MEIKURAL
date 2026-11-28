# Completed build and measured results

Final base release: **raag_v2_003**, 29 November 2026. Settings: `AI_system_v2/configs/system.json`. Generated payloads: ignored `AI_system_v2/artifacts/raag_v2_003/`.

## Recognition

| Evaluation unit | Top-1 | Scope |
|---|---:|---|
| Training | 332/332 | Training fit only; not generalisation |
| Selection, before temperature | 19/28 | Epoch/model selection used these groups |
| Selection, after temperature | 18/28 | Scores used by the final runtime |
| Separate calibration | 15/29 | Calibration/development support; not final testing |
| External performances | **11/20** | 55%; previously explored external development |
| External top-three ranking | **15/20** | 75%; all61 classes eligible |
| External overlapping windows | 820/2,567 | 31.94%; correlated windows, not independent songs |

Zero feature failures across all2,567 external windows. These numbers do not establish general reliability or performance on film songs, unseen traditions, arbitrary mixtures or unknown identities. Every external recording remains in the denominator. The earlier combined system’s leading candidate was correct on4/20; point improvement is not a new blind benchmark.

| External user-labelled class | Correct / total performances |
|---|---:|
| Bhairabi | 1/2 |
| Jog | 2/2 |
| Lalat | 2/2 |
| Marwa | 1/3 |
| Miya malhar | 1/5 |
| Shree | 2/3 |
| Todi | 2/3 |

The hardest measured class here is Miya malhar. No class-specific post-hoc tuning, relabelling or candidate restriction was applied. Prediction errors remain visible in both confusion matrices and saved analyses.

## Control comparison

| Fixed control | Selection macro recall | Selection accuracy | Parameters | Fit device |
|---|---:|---:|---:|---|
| Pitch MLP | 0.6522 | 19/28 | 227,133 | CUDA |
| Pitch + MERT fusion MLP | 0.2609 | 7/28 | 1,275,709 | CUDA |
| Pitch ridge | 0.5652 | 16/28 | 44,225 | CUDA |

The pitch model was selected internally. The fusion control performed worse; it was not selected because it sounded more sophisticated. The deployed small neural head uses CPU; expensive pretrained acoustic inference is unnecessary for the selected path. No encoder fine-tuning was performed.

## Provenance and corrections

- Import: 1,802 permitted development assets / 61 training concepts, inherited immutable corrected group roles. 1,450 training assets, 136 selection, 113 calibration and 103 OOD-calibration. No handpicked training/reference input. No sealed final/OOD extraction.
- Initial raw extraction: all1,802 assets succeeded. Twelve independent single-thread CPU workers, original MP3s referenced in place, no annotation tonic/pitch input.
- A synthetic octave-invariance test found floating-point bin-edge instability. Rounded cents at microcent numerical precision; rederived vectors from1,802 checksum-verified cached acoustic contours. No acoustic/label changes. Original and corrected cache protocols/receipts retained. Active protocol: `7e87da8cadf33420896c5327047292fe7c16e27fb38c83a008bd2087213e9238`.
- Experiment001 retained the inherited internal group aggregation. Experiment002 fixed overlap weighting and added explicit OOD/support evidence gates. Final003 retrained the identical predefined controls with copied source snapshots. Final external top-1/top-three remained11/20 and15/20. The changes corrected mechanics; they were not chosen to improve external scores.
- Derived feature caches are shared by relative symlink from002/003 to001’s feature tree. Nothing in `data/raw` or `data/AI_sys` was moved, modified or duplicated. Fresh preparation can create its own physical cache at the configured version path.
- Payload markers bind release metadata, portable weights, class ordering, references and reference rows. Source snapshots and package versions are stored. Frozen external evaluation binds the release and current protected-file listing. Preserve the archived version configurations and outputs; changing data/settings requires another version.
- OOD fit: 21 development groups, false-known maximum2/21 (9.52%). This is a fit constraint, not independent OOD accuracy. Sparse per-class calibration prevents a verified-identity assertion. No supported whole-performance hypothesis passed on the20 external recordings.

## Verification

- **70 tests passed** across the existing and new systems. New coverage: RMS/peak/silence, octave/transposition numerical invariance, timing/overlap consistency, short/silent cache behaviour and corruption refusal, real CPU optimisation/reload, local Host/token/job boundaries, acquisition deduplication/protection, staged/provisional labels, protected admission, actual replay/release fitting, failed-regression retention, rollback/withdrawal.
- Source/role verification confirms disjoint recording-group roles, training-only references, exclusion of external exact checksums, original development NPZ checksum, matching final fitted source snapshots and complete full-run markers.
- A new12-second permitted-training excerpt exercised actual raw pitch extraction, usable61-class inference, verified-cache reuse and matching repeated scores. It is a mechanics check, not a held-out accuracy claim.
- Live final service: root/JS/CSS/slideshow, asynchronous raw analysis, JSON export, score/pitch PNG, reference WAV, input range206 and learning-off state verified.
- Ruff, Node syntax, shell syntax, pip dependency checks and Git whitespace checks are recorded alongside the run. No public hosting was performed.
- Browser host unavailable: no interactive visual browser or PowerPoint verification is claimed. The slideshow is editable local HTML with keyboard navigation and browser Print/PDF, not a generated PPTX. Scientific plot images were inspected separately.

Real user feedback was not consolidated into the final model. Active-learning mechanics are tested with isolated fixtures; improved annotation efficiency or long-term learning benefit has not been measured. Independent reviewed pitch/Sa and fresh performer/domain evaluation remain necessary.

## Earlier Bhimpalasi failure: separate diagnostic

The user's `bhim_test.mp3` (2,619.47 seconds) now ranks Bhimpalas/Bhimpalasi first (comparative score0.2431), then Dhani0.1298 and Kafi0.0943. The identity is still insufficiently calibrated. This whole recording overlaps internal-validation excerpts, so it is not included as an additional independent success and was never fitted through feedback. Its score timeline also varies substantially; a correct aggregate candidate does not establish correct per-window musical understanding.

The real v2 learning-admission screen independently returned five protected validation-excerpt matches for that diagnostic. No feedback was staged or consolidated by this audit; the protected role remains intact.
