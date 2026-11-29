# MEIKURAL V3

V3 is designed as an **open-world musical analysis and learning system**: recognise familiar raags, analyse the development of a performance, organise unfamiliar patterns, and learn reviewed concepts while retaining earlier knowledge. An LLM plans evidence gathering and explains the results through a restricted musical tool interface.

**Status: experimental implementation, ready for training, 29 November 2026.** The executable reference profile uses frozen MERT sequences, the hierarchical V3 model, basic development evaluation, read-only LLM tools and reversible reviewed learning. Full V3 preparation/training has not been launched. Bounded CUDA smoke runs verify mechanics; they do not establish V3 recognition accuracy. The original architecture and research targets remain below as the design reference.

**Active profile: `raag_v3_002`.** The corrected pilot uses **all 61 admitted fitting concepts and all 332 fitting parent groups**, with one seed and three epochs. The earlier six-concept subset was only a mechanics fixture and is superseded. The launcher reuses compatible features and prepares the remaining assets before fitting. See the [current pilot scope](docs/pilot_all_known.json), [pipeline guide](docs/pipeline_002.md) and [historical bounded checks](docs/pipeline_002_summary.json). Neither the all-concept pilot nor the full campaign has started. Open-world novelty/discovery/learning code is separate from the known-concept head and still needs its training and evaluation.

## Run and train

From repository root:

```bash
.venv/bin/python3 AI_system_v3/run.py audit
.venv/bin/python3 AI_system_v3/run.py smoke --epochs 1
.venv/bin/python3 AI_system_v3/run.py serve
```

Open **http://127.0.0.1:8767**. The main profile truthfully shows that no trained V3 release exists until full fitting completes. It can inspect automatic pitch evidence; a smoke model remains an explicitly isolated mechanics fixture.

Launch complete preparation, resumable fitting and basic evaluation when ready:

```bash
bash AI_system_v3/scripts/train.sh
```

For the prepared short pilot first:

```bash
bash AI_system_v3/scripts/pilot.sh
```

Read [the training guide](docs/training.md), [actual implementation and remaining gates](docs/implementation.md), and [recorded basic checks](docs/run_summary.json). Runtime settings are [configs/system.json](configs/system.json). Additional-source access, independent pitch/section/role references and accepted-identity calibration remain gates; unavailable tasks are not fabricated. The optional Qwen3-32B service needs separately provisioned hardware and an isolated serving environment.

![End to end system](diagrams/01_system.svg)

The architecture combines a hierarchical acoustic/melody/rhythm model, evidence-backed concept memory, separate novelty detection/discovery and a local tool-using LLM. Initial training freezes the admitted encoder. Encoder adaptation is a later controlled experiment. Unknown groups stay provisional until reviewed; an LLM cannot publish a label or modify a model.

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

## Implementation order and intended result

The implementation follows versioned manifests, frozen-encoder sequence learning, optional reviewed task evidence, novelty/discovery, the LLM tool loop and reviewed learning. The [status report](docs/implementation.md) distinguishes executable components from unresolved research/annotation gates. Full learning remains an explicitly authorised release operation.

An intended interaction is: “These passages support candidate A; another recurring contour conflicts with it. Similar observations form provisional group U07. Review these two excerpts before naming or learning that group.” Every asserted observation has timestamps, measurement quality and source provenance. Failure to establish identity remains a useful result.

Earlier systems remain available: [V2 application](../AI_system_v2/README.md), [V1](../AI_system/README.md), [historical STFT](../STFT_trial/README.md). V3 imports compatible immutable identities and utilities; it does not overwrite their experiments or raw sources.
