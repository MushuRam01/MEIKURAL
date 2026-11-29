# MEIKURAL V3

V3 is designed as an **open-world musical analysis and learning system**: recognise familiar raags, analyse the development of a performance, organise unfamiliar patterns, and learn reviewed concepts while retaining earlier knowledge. An LLM plans evidence gathering and explains the results through a restricted musical tool interface.

**Active runtime: profile 003, prepared for the master campaign.** The original hierarchical V3 architecture is retained. Training corrections address the failed pilot; the campaign adds real MERT adapter fine-tuning, novelty/policy stages, passage geometry, a pinned local four-bit Qwen3-4B service, and Studio investigation tools. Read the [master guide](docs/master_003.md) for exact scope and scientific limits. Earlier 001/002 guides and diagrams are historical design/run evidence where they differ from that guide.

## Train and use

From repository root:

```bash
# Full resumable campaign; this is the master training command.
bash AI_system_v3/scripts/master.sh

# After training: local reasoning service plus the interface.
bash AI_system_v3/scripts/studio.sh
```

Open **http://127.0.0.1:8767**. Preview without training with `.venv/bin/python3 AI_system_v3/scripts/master.py`. Stop Studio before training. The master campaign has not been launched by this implementation pass.

All **61 fitting concepts and 332 fitting parent groups** remain present; 1,802 existing feature receipts were validated. No protected roles are promoted into fitting. Old disposable smoke/pilot runs were cleaned, retaining their [outcome summary](docs/history/pilot_002_outcome.json) and shared corpus features. Four real fitting examples were memorised in a bounded sanity check; that is not recognition accuracy.

The local LLM is pretrained and system prompted, with actual tool-call verification; it is not fine-tuned on invented explanation traces. Reviewed section/role/theka/lehra targets are still absent, so those outputs remain unavailable. See [master details](docs/master_003.md) and the [delivery checks](docs/master_003_checks.json) for measured verification and limitations.

![End to end system](diagrams/01_system.svg)

## Reading order

| Document | Contents |
|---|---|
| [Architecture overview](architechture/00_system_design.md) | Requirements, components, full inference flow and evidence semantics |
| [Perception and model specification](architechture/01_perception_models.md) | Audio, pitch/Sa hypotheses, sequence hierarchy, tensor shapes and parameter counts |
| [Data and supervision](architechture/02_data_and_supervision.md) | Saraga, additional sources, rights, splits, annotation campaign and eligibility |
| [Open-world and continual learning](architechture/03_open_world_learning.md) | Unknown decisions, provisional clusters, few-shot concepts, replay, rollback |
| [LLM and evidence](architechture/04_llm_and_evidence.md) | Concrete model choice, tools, prompt policy, knowledge grounding and failure handling |
| [Training and evaluation](architechture/05_training_evaluation.md) | Losses, schedules, predeclared controls, leakage controls and release gates |
| [Runtime and interfaces](architechture/06_runtime_interfaces.md) | Storage, APIs, schemas, compute estimates, privacy and reproducibility |
| [Delivery plan](architechture/07_delivery_plan.md) | Ordered implementation blocks and acceptance checks |
| [Decisions and risks](architechture/08_decisions_risks.md) | Decisions, alternatives, unresolved assumptions and requirement traceability |
| [Sources](references/sources.md) | Primary references, source-specific limitations and access checks |

## Concrete design artifacts

- [Design parameters](configs/design_v0_1.json): machine-readable defaults; **not an executable application config**.
- [Model revisions](references/model_pins.json): historical design snapshots; the current local model pin is recorded in the master guide.
- [Parameter budget](references/parameter_budget.json): exact proposed custom-module counts, separate from upstream checkpoint tensor totals.
- [Analysis schema](schemas/analysis.schema.json), [tool-result schema](schemas/tool_result.schema.json), and [synthetic analysis](examples/analysis.synthetic.json): proposed interface examples, not measured predictions.
- [Tool-request schema](schemas/tool_request.schema.json): nine allowlisted calls; no fitting or publication tool.
- [Diagram sources and rendered views](diagrams/README.md): six editable Graphviz diagrams, checked by rendering.

Check document links, JSON schemas/examples, refusal cases, model pins, module parameter counts and source/rendered diagram consistency from repository root:

```bash
.venv/bin/python3 AI_system_v3/scripts/check_design.py
```

This uses the existing Torch, jsonschema and Graphviz installation without audio processing, checkpoint loading or network access. It checks the specification's consistency, not recognition accuracy or musical correctness.

## Implementation order and intended result

The implementation follows versioned manifests, frozen-encoder sequence learning, optional reviewed task evidence, novelty/discovery, the LLM tool loop and reviewed learning. The [status report](docs/implementation.md) distinguishes executable components from unresolved research/annotation gates. Full learning remains an explicitly authorised release operation.

An intended interaction is: “These passages support candidate A; another recurring contour conflicts with it. Similar observations form provisional group U07. Review these two excerpts before naming or learning that group.” Every asserted observation has timestamps, measurement quality and source provenance. Failure to establish identity remains a useful result.

Earlier systems remain available: [V2 application](../AI_system_v2/README.md), [V1](../AI_system/README.md), [historical STFT](../STFT_trial/README.md). V3 imports compatible immutable identities and utilities; it does not overwrite their experiments or raw sources.
