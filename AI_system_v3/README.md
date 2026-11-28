# MEIKURAL V3 architecture

V3 is designed as an **open-world musical analysis and learning system**: recognise familiar raags, analyse the development of a performance, organise unfamiliar patterns, and learn reviewed concepts while retaining earlier knowledge. An LLM plans evidence gathering and explains the results through a restricted musical tool interface.

**Status: architecture specification v0.1, 29 November 2026.** This directory contains a proposed implementation contract, parameter specifications, diagrams and an experiment plan. It contains no trained V3 model or running application. Numbers marked targets or defaults are proposed; earlier V2 measurements remain historical evidence. The user's compute allowance permits a capable design; it does not supply missing independent performers or expert annotations.

![End to end system](diagrams/01_system.svg)

The selected direction is a hierarchical acoustic/melody/rhythm model, evidence-backed concept memory, separate novelty detection and discovery, and a local tool-using LLM. Training begins with frozen pretrained encoders and task-specific sequence learning. Encoder adaptation is a later controlled experiment. Unknown groups stay provisional until reviewed; an LLM cannot publish a label or modify a model.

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
- [Model revisions](references/model_pins.json): metadata-only snapshots, exact checkpoint revisions and admission status. No weights were downloaded.
- [Parameter budget](references/parameter_budget.json): exact proposed custom-module counts, separate from upstream checkpoint tensor totals.
- [Analysis schema](schemas/analysis.schema.json), [tool-result schema](schemas/tool_result.schema.json), and [synthetic analysis](examples/analysis.synthetic.json): proposed interface examples, not measured predictions.
- [Tool-request schema](schemas/tool_request.schema.json): eight allowlisted calls; no fitting or publication tool.
- [Diagram sources and rendered views](diagrams/README.md): six editable Graphviz diagrams, checked by rendering.

Check document links, JSON schemas/examples, refusal cases, model pins, module parameter counts and source/rendered diagram consistency from repository root:

```bash
.venv/bin/python3 AI_system_v3/scripts/check_design.py
```

This uses the existing Torch, jsonschema and Graphviz installation without audio processing, checkpoint loading or network access. It checks the specification's consistency, not recognition accuracy or musical correctness.

## First implementation and intended result

Start with versioned manifests and independent annotation references, then build a frozen-encoder sequence baseline, section/role evidence, unknown detection, the LLM tool loop, and reviewed learning. Each stage has an evaluation gate. Full learning remains an explicitly authorised release operation.

An intended interaction is: “These passages support candidate A; another recurring contour conflicts with it. Similar observations form provisional group U07. Review these two excerpts before naming or learning that group.” Every asserted observation has timestamps, measurement quality and source provenance. Failure to establish identity remains a useful result.

Earlier systems remain available: [V2 application](../AI_system_v2/README.md), [V1](../AI_system/README.md), [historical STFT](../STFT_trial/README.md). V3 imports compatible immutable identities and utilities; it does not overwrite their experiments or raw sources.
