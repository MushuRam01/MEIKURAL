# End-to-end implementation run — 29 November 2026

User authorised building the current target architecture, codebase cleanup and retraining. This authorises new supervised fitting, designated calibration extraction and bounded musical pilots, not automatic role changes or learning from evaluation recordings. Existing STFT_trial, raw audio and frozen experiments remain unchanged.

Execution: current system config is `configs/system.json`. Historical first supervised linear control is preserved under `system_v1`; development ridge controls under `system_v2` were selected using internal selection groups before handpicked model outputs. Final active release `system_v3` repeats the same predeclared recipe with final Python source snapshots; both profiles have weight differences exactly zero versus v2. No control was tuned on external outputs. Existing validation parent groups are split deterministically into disjoint epoch/control selection and calibration roles, without changing stage1_v1. Combined has 28 known selection and 29 known calibration groups. 100 source-learning-pool OOD-validation clips (18 parents) were encoded for calibration; six reserved original-test counterparts and final OOD identities remain sealed.

Software implementation checklist (independent musical validation is a separate open gate):

- [x] Root .venv/CUDA preflight; cached corpus/protection reuse.
- [x] Recording/parent/class-balanced supervised linear and ridge fitting with versioned models.
- [x] Separate known/OOD calibration and explicit insufficient-support states.
- [x] Training-only annotation import with review queue; no raw repairs.
- [x] Bounded melody/Sa and source-phrase pilot; independent human reference remains pending.
- [x] Shared raw-audio inference, overlap-aware timeline and duration-constrained decoding.
- [x] Local evidence/review interface and CLI.
- [x] Transactional staged feedback, duplicate protection, authorised retraining/consolidation/regression/rollback.
- [x] Focused tests, full permitted external report, deployment documentation and cleanup.

No reliable film-song, named pakad, instrument-general pitch, independently validated unknown rejection or learned musical grammar can be claimed without the corresponding evidence. Implemented experimental modules will expose these limits rather than silently claiming validated capability.


## Final measured completion

- Local app running at http://127.0.0.1:8765 using system_v3; default combined profile has 61 candidate classes. Root requirements/README and `AI_system/run.py` provide the unified install/run interface. Plain frontend assets are separated/formatted as HTML/CSS/JS. No historical CNN or raw data cleanup was performed.
- Active models: parent-balanced supervised ridge linear heads, CUDA-fitted, 39 primary / 61 combined classes. Standardised full features/lambda 0.01 selected in both. First AdamW controls and ridge development runs remain historical. Final Python source/package snapshots are saved with both models.
- Selection/calibration groups: primary 2/4 known, combined 28/29 known; combined has 21 OOD calibration groups including designated Durga/Deshkar learning-pool examples. Original test counterparts and final OOD sets remain sealed. Parent-role crossings are refused.
- Handpicked leading-candidate performance: primary 6/20 top-1 and 6/20 top-3; combined 4/20 top-1 and 6/20 top-3. All 2,567 windows succeeded per profile. Primary decisions are all unvalidated due sparse calibration; combined has 19 unmatched and one unvalidated class. No accepted whole-file decision, independent OOD claim or statistical improvement claim.
- Training-only annotation import: 2,369 phrase entries plus 125 section entries; 1,908 review items (1,903 undocumented flags, one malformed phrase, four strict decoded-boundary overruns). Originals retained. Five of eight bounded source phrases yielded usable raw-audio contour references. No expert-gold or corpus-wide melody validation was fabricated.
- Real CUDA raw/cached smoke: cosine 1.0, maximum coordinate difference 0.0; runtime protocol matched. Final live HTTP raw-audio job also ran musical extraction and five phrase comparisons. Actual one-second CPU inference passed, with different runtime protocol disclosed and prohibited from silent consolidation into the CUDA namespace.
- A 35-second re-encoded protected handpicked WAV was matched by four fingerprint tiles and refused for learning. This is an admission check, not certified independence. New files in protected folders are protected even before ordinary registry ingestion; changed external inventories stop learning/evaluation until a new audit.
- SQLite feedback: off by default, profile-scoped, explicit authorisation, staged reviewed label windows, duplicate/protocol/payload integrity gates, fixed-control candidate retraining, recalibration, development replay/regression checks, atomic activation, rollback and withdrawal. Unsure/Sa/feature notes do not silently become model training or gold. No real user feedback was consolidated. Tests use isolated synthetic fixtures, not fake labels in actual music memory.
- Final suite: 53 passed in 4.43 s. Ruff, dependency, shell, JavaScript syntax, HTML-ID binding and git whitespace checks passed. All model/source snapshots, protected roles, reports, 40 performance JSON/PNG pairs and completion markers reconciled. Frozen old retrieval choices/index/report/extraction hashes remain unchanged.
- Browser host was unavailable; real browser visual/interaction testing is not claimed. Live HTTP analysis jobs/static assets/plots/reference WAV/ranged input audio/missing-token 403 and default-off state passed; exported scientific plots were inspected. The local Flask service remains a research app, not a public hardened deployment.

Current instructions and mathematics: `AI_system/README.md`, `AI_system/docs/system.md`. Presentation guide: `play_tmp/system_demo.md`. Exact profile metrics: `play_tmp/records/system_implementation.json`; verification evidence: `play_tmp/records/system_verification.json`.

Open scientific gates: independently reviewed pitch/Sa/phrase references, broader performer coverage, validated musical/acoustic fusion, learned temporal grammar, real film-song/mixture/domain assessment and demonstrated active-learning label efficiency. The optional LLM is not installed. Implemented experimental software is not proof that the full target research capability is solved.
