"""Build editable Beamer slides and a complete current tool/prompt appendix."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "AI_system_v4"))
import bootstrap  # noqa: F401
from meikural.tools import catalogue


def tex(value):
    special = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(special.get(c, c) for c in value)


def main():
    tools = catalogue()
    assert len(tools) == 70, "Review the slide plan after registry changes"
    descriptions = {
        "search_corpus": "Source passages with page or line citations.",
        "get_aroha_avaroha": "Documented ascent and descent patterns.",
        "find_raags_by_swaras": "Rank compatible note sets conservatively.",
        "swara_sequence": "Stable note candidates relative to estimated Sa.",
        "get_page": "Source page or text block and its provenance.",
        "stage_correction": "Save an unreviewed label without applying learning.",
        "dispatch": "Delegate a typed task to one specialist.",
        "finalise": "Submit a typed report with evidence and limitations.",
        "request_user_input": "Scope clarification in interactive API mode.",
        "encoder_info": "Dimension, readiness and classifier compatibility.",
        "spectrogram": "Absolute or tonic-relative STFT plot.",
        "classification_baseline": "Compatible CNN or historical V2 classifier control.",
        "trajectory": "Chronological vectors and reference candidates.",
        "find_changes": "Heuristic changes between adjacent vectors.",
    }
    overrides = {
        "dispatch": "Master action",
        "finalise": "Master action",
        "stage_correction": "Human UI only",
        "request_user_input": "Master API only",
    }
    frames, manifest = [], []
    for role in ("acoustic", "knowledge", "geometry", "master"):
        entries = [(n, s) for n, s in tools.items() if s["role"] == role]
        pages = math.ceil(len(entries) / 7)
        per_page = math.ceil(len(entries) / pages)
        for page in range(pages):
            frames.append(
                r"\begin{frame}{"
                + role.title()
                + " tools "
                + str(page + 1)
                + "/"
                + str(pages)
                + "}\n"
                + r"\smalltable"
                + "\n"
                + r"\begin{tabularx}{\textwidth}{@{}P{4.0cm}XP{2.0cm}@{}}"
                + "\n"
                + r"\toprule Name & Function & Caller\\\midrule"
                + "\n"
            )
            for name, spec in entries[page * per_page : (page + 1) * per_page]:
                description = descriptions.get(name, spec["description"])
                caller = overrides.get(name, role.title())
                frames.append(
                    r"\texttt{"
                    + tex(name)
                    + "} & "
                    + tex(description)
                    + " & "
                    + tex(caller)
                    + r"\\"
                    + "\n"
                )
                manifest.append(
                    {
                        "name": name,
                        "role": role,
                        "caller": caller,
                        "description": description,
                        "arguments": spec["model"].model_json_schema(),
                    }
                )
            frames.append(
                r"\bottomrule\end{tabularx}"
                + "\n"
                + r"\source{Current V4 P0 registry. Availability depends on prepared data, references and reviewed sources.}"
                + "\n"
                + r"\end{frame}"
                + "\n\n"
            )
    assert len(manifest) == len(tools) and len(
        {row["name"] for row in manifest}
    ) == len(tools)
    (HERE / "tool_catalogue.tex").write_text("".join(frames))
    prompt_text = "# Exact V4 system-prompt snapshot\n\nThese are the four static role files. At runtime the controller appends actual allowed tool schemas, task/evidence state, interactive-mode restrictions and, when enabled, Full coverage evidence instructions. This is one physical local model, not four independent model services.\n\n"
    sources = [
        "presentation/plan.txt",
        "STFT_trial/README.md",
        "STFT_trial/src/ver1/config.json",
        "AI_system/README.md",
        "AI_system/architechture/14_full_retrieval_results.md",
        "AI_system_v2/README.md",
        "AI_system_v2/docs/method.md",
        "AI_system_v2/docs/results.md",
        "AI_system_v3/docs/master_003.md",
        "AI_system_v3/configs/system.json",
        "AGENTS.md",
        "AI_system_v4/README.md",
        "AI_system_v4/docs/implementation.md",
        "AI_system_v4/docs/pretrained_encoders.md",
        "AI_system_v4/docs/textbook_intake.md",
        "AI_system_v4/docs/full_coverage.md",
        "AI_system_v4/docs/full_coverage_checks.json",
        "AI_system_v4/build_guide/MEIKURAL_V4_Implementation.md",
        "AI_system_v4/configs/system.json",
        "AI_system_v4/configs/pretrained.json",
        "AI_system_v4/meikural/tools.py",
        "AI_system_v4/meikural/coverage.py",
        "AI_system_v4/meikural/orchestrator.py",
    ]
    for role in ("master", "acoustic", "knowledge", "geometry"):
        path = ROOT / f"AI_system_v4/prompts/{role}.txt"
        source = path.read_text()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append(str(path.relative_to(ROOT)))
        prompt_text += f"## {role.title()}\n\nSource: `{path.relative_to(ROOT)}`\n\nSHA-256: `{sha}`\n\n```text\n{source.rstrip()}\n```\n\n"
    (HERE / "prompts.md").write_text(prompt_text)
    (HERE / "sources.json").write_text(
        json.dumps(
            {
                "technical_base_commit": subprocess.check_output(
                    ["git", "log", "-1", "--format=%H", "--", "AI_system_v4"],
                    cwd=ROOT,
                    text=True,
                ).strip(),
                "sources": {
                    p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                    for p in sources
                },
                "registered_entry_count": len(tools),
                "by_role": dict(Counter(s["role"] for s in tools.values())),
                "tools": manifest,
            },
            indent=2,
        )
        + "\n"
    )
    build = HERE / ".build"
    build.mkdir(exist_ok=True)
    for _ in range(2):
        result = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory=.build",
                "meikural.tex",
            ],
            check=False,
            cwd=HERE,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            print(result.stdout[-5000:])
            raise SystemExit(result.returncode)
    log = (build / "meikural.log").read_text()
    overflows = re.findall(r"Overfull \\[hv]box[^\n]*", log)
    if overflows:
        print("\n".join(overflows))
        raise SystemExit("Fix slide overflow before delivery")
    shutil.copy2(build / "meikural.pdf", HERE / "MEIKURAL.pdf")
    print(
        f"Built {HERE / 'MEIKURAL.pdf'}; {len(tools)} registered entries in {len({s['role'] for s in tools.values()})} roles"
    )


if __name__ == "__main__":
    main()
