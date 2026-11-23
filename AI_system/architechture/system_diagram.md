# Target architecture and current boundaries

```mermaid
flowchart TD
    RAW["Saraga · external datasets · supplied audio"] --> AUDIT["1. Registry and audit\nInitial Saraga audit complete"]
    AUDIT --> ROLE{"Reviewed roles and leakage-safe splits\nPending"}
    ROLE --> LEARN["Approved learning recordings"]
    ROLE --> VAL["Validation recordings"]
    ROLE --> TEST["Protected evaluation recordings"]
    LEARN --> AUDIO["Sample-exact audio windows and masks\nWhole-recording pipeline pending"]
    VAL --> AUDIO
    TEST --> AUDIO
    AUDIO --> ENC["2. Frozen MERT-v2-30s\nPinned adapter + bounded smoke complete"]
    AUDIO --> MELODY["Parallel recording-Sa and pitch evidence\nPending"]
    ENC --> STORE["Versioned feature store\nSummaries · ordered trajectories · provenance"]
    MELODY --> STORE
    STORE --> FIT["Fit reference and concept memory\nEligible learning episodes only"]
    STORE --> QUERY["Query features"]
    FIT --> MEMORY["Trusted passages and raag distributions"]
    MEMORY --> RET["3. Exact retrieval baseline"]
    QUERY --> RET
    QUERY --> TEMP["4. Temporal model\nHMM first"]
    MEMORY --> TEMP
    VAL --> CAL["5. Calibration\nSeparate known and OOD validation"]
    RET --> DEC["Evidence-based decision and timeline\nKnown · ambiguous · mixed · transition\nInfluenced · unknown · insufficient audio"]
    TEMP --> DEC
    CAL --> DEC
    DEC --> EVID["Structured evidence and playable references"]
    EVID --> UI["6. Local interface\nOptional evidence-grounded local LLM"]
    EVID --> ACTIVE["7. Active-learning selector\nUncertainty · novelty · diversity"]
    ACTIVE --> HUMAN["User review\nLabel · interval · unsure"]
    UI --> HUMAN
    HUMAN --> STAGE["Reversible staging ledger"]
    STAGE --> AUTH{"User authorises consolidation?"}
    AUTH -->|Yes| UPDATE["8. Memory and small-model update\nReplay · validation · regression gate"]
    AUTH -->|Not yet| STAGE
    UPDATE --> VERSION["Publish version or retain previous version"]
    VERSION --> MEMORY
    TEST --> EVAL["Independent evaluation\nNever enters reference fitting"]
    DEC --> EVAL
```

Only the initial audit and encoder adapter have execution evidence. Arrows passing validation/test data through a shared extractor do not permit those episodes to enter fitting or reference memory. That eligibility boundary must be enforced in the registry, feature access and index builder. The frozen encoder supplies features; the acquisition policy supplies active learning; authorised consolidation supplies continual learning. These are separate responsibilities.
