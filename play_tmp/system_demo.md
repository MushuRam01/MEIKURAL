# Current working prototype: presentation guide

29 November 2026. Start with the [AI-system guide](../AI_system/README.md) and [implemented methods/limits](../AI_system/docs/system.md).

```bash
source .venv/bin/activate
python3 AI_system/run.py serve
```

Open http://127.0.0.1:8765. Current base release is system_v3; the music encoder remains frozen. Source-snapshotted small classifiers were fitted on CUDA.

```mermaid
flowchart LR
    A[Raw audio] --> B[Frozen MERT]
    A --> C[Experimental pitch and recording Sa]
    B --> D[Trained classifier + reference retrieval]
    C --> E[Measured contours + source phrase comparisons]
    D --> F[Timeline and cautious decision]
    E --> F
    F --> G[Evidence, playback and user review]
    G --> H[Staged label feedback]
    H --> I[Explicit authorised update]
    I --> J[Replay, retrain, recalibrate, regression gate]
    J --> K[Publish compatible version or keep old model]
```

A short honest demonstration:

1. Open a saved analysis. Show the leading candidates, model decision and unresolved duration; distinguish scores from musical truth.
2. Open the saved raw training-excerpt smoke with melody enabled. Show absolute/relative pitch, estimated Sa, its alternatives and experimental phrase comparisons. This is a training-source mechanics example, not independent accuracy.
3. Play a retrieved source passage. It is evidence to inspect, not proof of a unique raag or a causal musical explanation.
4. Show results for all 20 handpicked files: strict leading candidate 6/20, combined 4/20. Both are weak. Primary lacks calibration support; combined abstains on all 20. No general Bollywood or unknown-raag accuracy claim follows.
5. Explain the feedback flow with learning initially off. New labels are staged; they never train automatically. A real update needs an independent permitted learning recording and explicit review/authorisation. Protected handpicked/calibration/test data will be refused, including a detected re-encoded excerpt.
6. Show version/rollback controls and the tested publication/failed-regression/withdrawal paths. Actual publication tests used an isolated synthetic fixture, not fabricated new musical labels in the real memory.

Implemented end-to-end software is different from validated scientific capability. We have a trained concept model, local musical-evidence baseline, decision/review interface and controlled update mechanism. Independent pitch/Sa review, stronger performer coverage, validated fusion/grammar and genuine film-song/mixed-raag testing remain open.

The optional LLM is not installed; current explanations are deterministic and tied to result fields. Browser automation was unavailable; API flows, syntax, plots and learning guards were tested. No real user feedback was consolidated during implementation.
