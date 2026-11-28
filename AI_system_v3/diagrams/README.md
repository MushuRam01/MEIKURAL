# Architecture diagrams

Six editable Graphviz sources and matching rendered SVGs accompany the specification. Blue nodes are processing/storage, green nodes are inputs or useful outputs, yellow nodes are policies/gates, purple is the LLM, and red/orange marks protected evaluation or update risks. Dashed arrows indicate controlled feedback/tool/version transitions. Colours supplement the text labels.

| Diagram | Rendered | Editable source | Related specification |
|---|---|---|---|
| End to end system | [SVG](01_system.svg) | [DOT](01_system.dot) | [Overview](../architechture/00_system_design.md) |
| Perception and parameter hierarchy | [SVG](02_perception.svg) | [DOT](02_perception.dot) | [Models](../architechture/01_perception_models.md) |
| LLM evidence loop | [SVG](03_llm.svg) | [DOT](03_llm.dot) | [LLM](../architechture/04_llm_and_evidence.md) |
| Discovery and learning lifecycle | [SVG](04_learning.svg) | [DOT](04_learning.dot) | [Learning](../architechture/03_open_world_learning.md) |
| Data roles and derivative inheritance | [SVG](05_data_roles.svg) | [DOT](05_data_roles.dot) | [Data](../architechture/02_data_and_supervision.md) |
| Runtime and atomic release | [SVG](06_runtime.svg) | [DOT](06_runtime.dot) | [Runtime](../architechture/06_runtime_interfaces.md) |

Regenerate an individual diagram from repository root with the installed Graphviz:

```bash
dot -Tsvg AI_system_v3/diagrams/01_system.dot -o AI_system_v3/diagrams/01_system.svg
```

Render all six before publishing a changed diagram. SVGs are architecture deliverables; local PNG inspection previews belong in ignored `AI_system_v3/artifacts/design_preview/`. These diagrams describe the proposed system, not already deployed services.
