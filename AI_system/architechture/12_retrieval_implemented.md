# Exact retrieval block implemented — 28 November 2026

Implementation plan 11 is now implemented and mechanically verified. This is the next reasoning baseline after the frozen encoder/data foundation; full-corpus development execution remains pending.

## Implemented

Scoped extraction fingerprints, durable per-run/per-asset coverage records, verified summary catalogue, immutable training-only exact indexes, grouped cosine retrieval, raw/cached query interfaces, duration-weighted rankings, group-level validation metrics/baselines, and frozen-choice/final-test guards. Code lives in `features/catalog.py`, `retrieval/{index,query}.py`, `evaluation/retrieval.py`, with the scoped update in `features/cache.py`. New settings: `configs/retrieval.json`; no frozen stage/audio/common/encoder source or scientific settings were changed.

The broad all-credited-musician split component is not a neighbour-voting unit. Duplicate-linked parent groups limit repeated evidence; artist metadata remains an independent disclosure. New modules outside extraction dependencies no longer invalidate waveform features. Historical cache namespaces are not silently migrated.

## Execution evidence

31 focused tests pass. A real CUDA integration check cached five windows, resumed all five, built/reloaded three training-reference entries from distinct parents, queried one validation window, and checked raw/cached retrieval agreement on one short HF training clip. Additional bounded cache CLI and raw-query CLI checks passed. A full-index attempt with missing features was correctly refused, publishing no partial full index.

The tiny index and one validation query are explicitly labelled smoke. Their scores are not generalisation measurements. No k choice was frozen from these examples; no protected real test or final OOD queries were opened; no bulk extraction or model fitting ran.

## Immediate remaining execution

With explicit bulk-run authorisation: extract the 9,382-window training/validation union, build the primary and combined full indexes, evaluate the predeclared k values on validation, review coverage, then freeze baseline choices. Final evaluations follow only after that freeze and an explicit run request. Current strict/combined split limitations remain unchanged.

The next implementation branch after the retrieval baseline is reliable audio-only melody/tonic and validated musical-feature/phrase evidence. Cosine neighbours and vote support cannot yet establish named pakad claims or calibrated unknown decisions. This implementation does not add an LLM or active-learning policy.

Commands, metric definitions and integrity boundaries: [retrieval implementation guide](../docs/retrieval.md). Current human/machine running records: `play_tmp/running_record.md` and `play_tmp/records/retrieval_verification.json`.
