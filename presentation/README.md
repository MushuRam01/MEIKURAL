# MEIKURAL presentation

Open **[MEIKURAL.pdf](MEIKURAL.pdf)** for the 16:9 slide deck. The editable source is **[meikural.tex](meikural.tex)**. This is a LaTeX/Beamer presentation, not a PowerPoint file.

The deck follows the order of the supplied [plan.txt](plan.txt). It uses short explanations, editable architecture/timeline diagrams and tables. The complete tool reference comes before the demo. Historical attempts remain distinct: V2 improved an exposed development result, and V3 finished six fitted members before its user-requested stop. Neither is described as proof of general recognition failure or success.

## Slide map

| Plan item | Slides |
| --- | --- |
| MEIKURAL title | 1 |
| Motivation and intended system | 2–3 |
| Four earlier attempts | 4 |
| Historical STFT classifier and its limits | 5–6 |
| AI V1 architecture and measured limitations | 7 |
| AI V2 motivation, representation and unresolved goals | 8–9 |
| AI V3 architecture and campaign stop | 10–11 |
| V4 section break and philosophy | 12–13 |
| V4 architecture, data, chunking and CNN | 14–19 |
| Native encoders, geometry, acoustics and books | 20–22 |
| Local Qwen, roles, system prompts and evidence loop | 23–25 |
| Full coverage collection and limits | 26 |
| Encoder/tool compatibility | 27 |
| Catalogue introduction and every registered P0 entry | 28–40 |
| Studio demonstration | 41 |
| Current results, limitations and future evaluation examples | 42 |
| Source and editable-material map | 43 |

## Exact tools and prompts

- [tool_catalogue.tex](tool_catalogue.tex) contains all **70 registered P0 entries**:22 acoustic,15 knowledge,21 geometry and12 master/control entries. P1 proposals are excluded because they are not advertised runtime tools.
- Each row includes its exact name, one-line function and caller. `dispatch` and `finalise` are master actions, `stage_correction` belongs to the human UI, and interactive user requests are disabled in Studio's one-shot mode.
- The compatibility slide distinguishes fitted CNN heads, native encoders without heads, valid-block-dependent melodic geometry, independent acoustic/book tools and source-dependent phrase/rule tools.
- [prompts.md](prompts.md) preserves the exact four current static role prompts with hashes. Runtime schemas, state, noninteractive restrictions and Full coverage instructions supplement them; they are described explicitly rather than represented as static prompt text.
- [sources.json](sources.json) records source hashes and the complete tool schemas/callers used to build these slides. It references repository source material and existing reports, not a new audio evaluation.

## Rebuild

From the repository root, with the existing V4 runtime and TeX Live installed:

```bash
.venv/bin/python3 presentation/build.py
```

The builder regenerates the tool reference and exact prompt snapshot, compiles twice, refuses any LaTeX overfull box, and copies the final PDF here. It does not prepare music, run Qwen, load an acoustic checkpoint, fit a model or alter a reference index. Temporary compiler files and QA images remain in ignored `.build/`.

For layout-only edits using the committed generated appendix, an ordinary Beamer installation can compile without the AI runtime:

```bash
cd presentation
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build meikural.tex
cp .build/meikural.pdf MEIKURAL.pdf
```

## Demo notes

The technical change was pushed separately as `bfe1c7e`. Restart Studio and refresh the browser before demonstrating the new checkbox:

```bash
.venv/bin/python3 AI_system_v4/run.py
```

Select the encoder before preparing a new query. Direct reference matching is optional before Qwen. With **Full coverage** on, Python attempts every prepared chronological window and collects acoustic evidence at start/middle/end passages. The UI/ledger report embedding coverage and detailed acoustic coverage separately. Overall investigation time/tool/dispatch ceilings are unlimited, while repair, per-task and output/context guards remain. A returned failed investigation remains a failure even if its background job finished.

The deck presents an experimental investigator. Low CNN selection results, unvalidated pretrained recognition, uncertain musical explanations, missing reviewed rules and staged-only corrections remain visible. New recordings and genuinely unseen raag identities are different evaluation problems. No new inference or recognition benchmark was run for this presentation.
