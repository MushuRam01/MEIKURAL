# MEIKURAL V4 presentation

The deck is now exclusively V4. Open [MEIKURAL.pdf](MEIKURAL.pdf); edit [meikural.tex](meikural.tex). It covers motivation, the current architecture, data/encoders, mathematical intuition, acoustic/geometry/knowledge tools, Qwen permissions, enforced initial knowledge, Full coverage, all70 registered tool entries, demo and limitations. Earlier-generation history slides were removed. The optional historical classifier control is listed only as an existing V4 tool capability.

The comprehensive article is [v4_guide.tex](v4_guide.tex). Exact role prompts and tool/source snapshots are in prompts.md and sources.json. Rebuild the slides from the repository root with `.venv/bin/python3 presentation/build.py`. Compile the guide with `pdflatex -output-directory=presentation/.build presentation/v4_guide.tex`.

The enforced knowledge stage runs candidate-specific structured lookups and cited text search before Qwen delegation. Missing rules remain unavailable. Swara/taal tools require justified inputs. More hypotheses can be investigated through existing agent tools. This stage is distinct from exhaustive acoustic understanding or verified recognition. Existing full-coverage and provenance guards remain.
