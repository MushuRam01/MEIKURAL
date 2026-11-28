# Current system architecture

```mermaid
flowchart TD
    A[Raw audio] --> B[Arithmetic mono · gain limits · continuous resampling]
    B --> C[Automatic melody contour]
    B --> D[Recording-level Sa observations]
    D --> E[Octave-folded tonic consensus]
    C --> F[Pitch occupancy · delayed movement · local intervals]
    E --> F
    F --> G[Task-trained 724 → 256 → 128 → 61 neural model]
    G --> H[Window scores · real-duration aggregation]
    H --> I[Candidate sets · support and rejection evidence]
    F --> J[Training-only reference passages]
    G --> K[Feature-group ablation]
    I --> L[Local interface · evidence export · slideshow]
    J --> L
    K --> L
    L --> M[Uncertainty and diversity review requests]
    M --> N[Human correction · staged records]
    N --> O[Explicit consolidation authorisation]
    O --> P[Protected-source and duplicate screening]
    P --> Q[Original-data replay · candidate fitting]
    Q --> R[Development regression and payload checks]
    R --> S[Atomic version activation or refusal]
    S --> G
    S --> T[Rollback and withdrawal]
```

The main representation is learned from musical descriptors, not from filenames or test labels. Pretrained MERT was tested as a fusion control and rejected by internal selection. Retrieval and ablation supply inspectable evidence; no LLM assigns acoustic truth. A rejected candidate release does not modify the active model.

See [build decisions](01_build_decisions.md), [methods](../docs/method.md) and [measured results](../docs/results.md). The complete system is operational, while reliable general recognition and active-learning efficiency remain unproven.
