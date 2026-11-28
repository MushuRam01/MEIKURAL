# AI-system architecture workspace

This directory records research decisions and measured findings. Implementation/deployment documentation goes in `../docs/` when blocks are finalised.

1. [System plan, traceability, assumptions, phases and risks](00_system_plan.md)
2. [Measured Saraga audit](01_dataset_audit.md)
3. [Registry and split planning: next block](02_inventory_next_block.md)
4. [Pinned frozen encoder setup](03_encoder_bootstrap.md)
5. [Exact verification results](04_verification.md)
6. [Architecture diagram](system_diagram.md)

Small tracked reports live in `inventory/`. Full local inventory and model artifacts live under ignored `../artifacts/`. The merged inventory preserves **150 protected evaluation-only clips**; experiment-specific final labels, splits and fitting flags are now frozen in `stage1_v1` (see item 11). The authorised protected full frozen-feature/retrieval run is now complete (item 16); no encoder gradient training ran.

7. [Additional Hugging Face source assessment](05_additional_source_assessment.md)

8. [Completed two-source integration](06_merged_dataset_inventory.md)

9. [Coherent downstream dataset layout and storage contract](07_coherent_dataset_layout.md)

10. [Latest current-state execution check](08_current_state_check.md)

11. [Finalised first pipeline stage](09_stage1_finalised.md)

12. [Open-song feature-level evidence goal](10_open_song_evidence_goal.md)

13. [Immediate extraction and retrieval implementation plan](11_retrieval_implementation_plan.md)

14. [Implemented exact-retrieval baseline](12_retrieval_implemented.md)

15. [Full run and protected handpicked validation plan](13_full_run_handpicked_plan.md)

16. [Completed full retrieval run, artist-scope correction and measured validation](14_full_retrieval_results.md)

17. [Read-only architecture-readiness audit and annotation/representation findings](15_architecture_readiness_audit.md)

18. **[Current target AI architecture and full build order](16_target_ai_architecture.md)** — proposed redesign; existing frozen experiments retained.

19. **[Implemented end-to-end research prototype, fitting/evaluation and remaining gates](17_system_implementation.md)** — current application entry: `../README.md`.

20. [Repository review and discussion directions for V3](18_v3_repository_review.md) — generation comparison, support constraints and open scope; no V3 model selected.

21. [V3 musical intelligence target](19_v3_product_target.md) — user requirements for familiar/unfamiliar raags, structural evidence and learning; implementation choices remain open.
