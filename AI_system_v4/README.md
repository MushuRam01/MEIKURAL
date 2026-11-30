# MEIKURAL V4

A local Hindustani music investigator with a small scratch CNN, source-backed acoustic/geometry tools, one Qwen3-VL-4B serving four logical roles, and an encoder-selectable Studio.

**D64 is trained and indexed under `meikural_v4_002`.** All 1,586 fitting/selection assets are prepared. The user-launched D64 run stopped after six epochs and its saved model scored only 1/28 correct on grouped development selection; recognition quality is poor. D128 and D256 are also complete; D256 scored2/28 on grouped selection. D512/D1024 remain optional separate runs. Frozen CultureMERT and MuQ are integrated and provisioned; the user has completed both full fitting indexes and separate selection feature sets. See [reference encoding](docs/pretrained_encoders.md) and [development evaluation](docs/evaluation.md). See [individual encoder training and Studio budgets](docs/encoder_training.md).


For a quick working demonstration, use the [prepared MuQ demo and short guide](docs/demo.md). No full evaluation is required. **Find reference matches** returns real encoder evidence directly; Qwen can then investigate and explain it.

From the repository root:

```bash
# Open the interface now: http://127.0.0.1:8769
.venv/bin/python3 AI_system_v4/run.py

# Resume/verify D64, or prepare it if required on another installation.
.venv/bin/python3 -u AI_system_v4/train.py --resume --embedding-dim 64

# Optional: compare all five dimensions; completed D64 is verified/reused.
.venv/bin/python3 -u AI_system_v4/train.py --resume

# Readiness and focused tests; neither launches corpus fitting.
.venv/bin/python3 AI_system_v4/run.py --status
.venv/bin/python3 AI_system_v4/run.py --self-test
```

The five encoder dimensions are **64, 128, 256, 512 and 1024**, using the same three-convolution architecture and shared preprocessing. With 61 classes they contain 85,085 to 881,885 parameters. Studio selects each encoder together with its matching classifier, class map and fitting-only index. Unavailable choices are labelled; acoustic and book tools can operate before CNN training. Qwen is pretrained/system-prompted, not fine-tuned.

The existing workstation dependencies and pinned VLM have been provisioned. On another checkout, use `bash AI_system_v4/scripts/setup_runtime.sh` after restoring the original local corpus and dataset artifacts. V4-only dependencies live under ignored `artifacts/runtime/`; the root CUDA Torch and V1–V3 installations are preserved. Release Qwen GPU memory or stop Studio before training.

[CultureMERT/MuQ setup and compatibility](docs/pretrained_encoders.md) · [Training efficiency and fresh-run details](docs/training_efficiency.md) · [Full implementation, architecture, parameters and commands](docs/implementation.md) · [Exact build checks](docs/build_checks.json) · [Music preprocessing](docs/music_preparation.md) · [Original dataset report](docs/dataset_preparation.json) · [Book intake](docs/textbook_intake.md) · [Implementation contract](build_guide/MEIKURAL_V4_Implementation.md)

Data live under `data/v4/`: relative read-only source links, versioned metadata and roles, masks/chunk indexes, isolated derived music caches and the knowledge store. The source view retains all 2,068 corpus assets plus 20 protected external assets. Only the inherited 1,450 fitting assets/332 parents/61 concepts enter fitting or reference memory. Other roles remain separate, including sealed tests; no chunk-random split or hidden class reduction is used. Keep the original raw trees in place.

The supplied PDF is page-indexed; the supplied text book is indexed with real line citations. There are no reviewed structured musical rules yet. Unreviewed text, notation, Sa/pitch and heuristic musical candidates are never promoted to gold automatically. Feedback is staged only; no automatic admission, memory update or model fitting occurs. V3 remains stopped with its trained weights preserved.

## Update local knowledge

Text files under `data/v4/knowledge/web_text/` use the same knowledge-agent search/source/page tools as the books, with local line citations. Index current additions without training or audio work:

```bash
.venv/bin/python3 AI_system_v4/run.py --update-knowledge
```

The current intake registered365 web-text files alongside the two original books. Rerun after adding files. Registered snapshots remain immutable and changed contents get new source IDs. Refresh Studio/start a new investigation to use the current corpus; the text index itself does not require a service restart. See [intake and citation behavior](docs/textbook_intake.md#local-web-text-corpus). Source claims remain unreviewed; no structured musical rules or learned weights are created.
