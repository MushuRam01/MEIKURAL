# MEIKURAL: the complete system we are working towards

Current design proposal, 28 November 2026. Full specification: [target architecture](../AI_system/architechture/16_target_ai_architecture.md). Measured basis: [readiness audit](../AI_system/architechture/15_architecture_readiness_audit.md). This is a design, not a claim that the missing modules work today.

The goal is to take raw music, identify reliable local raag evidence, explain the observations and uncertainty, and improve when you authorise learning from reviewed examples. A Bollywood song need not receive a forced whole-song raag label.

```mermaid
flowchart TD
    A[Raw audio] --> B[Identity, timing, quality and role checks]
    B --> C[Frozen pretrained music encoder]
    B --> D[Melody, pitch and tuning hypotheses]
    C --> E[Small trained raag/concept models]
    D --> F[Measured musical features and reviewed phrase matches]
    R[Approved reference performances and musical knowledge] --> E
    R --> F
    E --> G[Combine local evidence and musical time]
    F --> G
    G --> H[Calibrated hypotheses or abstention]
    H --> I[What / where / why / uncertainty / playable references]
    I --> J[Targeted human review]
    J --> K[Staged corrections and new examples]
    K --> L{You authorise an update}
    L -->|Yes| M[Retrain small models, update memory, recalibrate and check retention]
    M -->|Publish a compatible new version| R
    I --> N[Optional language explanation]
```

| Part | What it contributes | What is learned |
|---|---|---|
| Pretrained perception | A reusable description of sound | Already pretrained; initially frozen |
| Raag models | Task-specific discrimination beyond raw similarity | Small supervised heads/prototypes from approved examples |
| Musical evidence | Pitch/register/movement and verified passage matches | Pretrained extraction; reviewed examples; optional later learned matching |
| Temporal reasoning | Consistency, local changes and unresolved intervals | Small model only when ordered data supports it |
| Open-world decisions | Supported, ambiguous, unmatched or insufficient evidence | Calibration on designated known/OOD development evidence |
| Review loop | Select useful new examples and retain past capabilities | Authorised memory/small-model updates with replay and rollback |

We should retain the current dataset registry, decoder, masks, frozen encoder, feature cache and measured retrieval baseline. We should not treat its 20% handpicked accuracy as the finished system or a reason to infer that MERT contains no usable information.

The new audit found 38 training phrase files with 2,369 structurally valid timed entries across 28 raags. Of those, 64 entries across 22 raags carry the published raag-representative flag. Other flags and three structural/timing issues require review. Pitch/tonic files are automatically derived diagnostics, not independent gold references. Forty of Saraga's 61 raags have only one recording; data support must be exposed rather than hidden behind thousands of chunks.

A future user-visible result could retain measured features and related passages while reporting that whole-song identity is unsupported. It must distinguish a measured contour, a similar annotated passage and a learned raag hypothesis. Only an actual validated detector/reference can support a named musical claim.

**Build next:** annotation import/review, a small independently reviewed pitch/Sa development reference, and a bounded raw-audio pitch/tonic pilot. Then train a small cached-feature classifier as a control, build reviewed phrase matching, and test fusion/temporal decisions. Add calibrated open-world results and the authorised learning loop once their evaluation gates pass. No new training or dataset role changes were performed for this redesign.
