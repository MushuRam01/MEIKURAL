# AI-system architecture workspace

This directory records research decisions and measured findings. Implementation/deployment documentation goes in `../docs/` when blocks are finalised.

1. [System plan, traceability, assumptions, phases and risks](00_system_plan.md)
2. [Measured Saraga audit](01_dataset_audit.md)
3. [Registry and split planning: next block](02_inventory_next_block.md)
4. [Pinned frozen encoder setup](03_encoder_bootstrap.md)
5. [Exact verification results](04_verification.md)
6. [Architecture diagram](system_diagram.md)

Small tracked reports live in `inventory/`. Full local inventory and model artifacts live under ignored `../artifacts/`. The merged inventory preserves **150 protected evaluation-only clips**; experiment-specific final labels, splits and fitting flags are now frozen in `stage1_v1` (see item 11). No corpus-wide extraction or training has run.

7. [Additional Hugging Face source assessment](05_additional_source_assessment.md)

8. [Completed two-source integration](06_merged_dataset_inventory.md)

9. [Coherent downstream dataset layout and storage contract](07_coherent_dataset_layout.md)

10. [Latest current-state execution check](08_current_state_check.md)

11. [Finalised first pipeline stage](09_stage1_finalised.md)
