"""Single entry point for the current system; historical experiment CLIs remain valid."""

import argparse
import json
import os
import subprocess
import sys

from ragsense.common import ROOT, save_json
from ragsense.runtime import config


def main():
    parser = argparse.ArgumentParser(
        description="MEIKURAL local evidence and controlled-learning system"
    )
    parser.add_argument("--config", default=str(ROOT / "AI_system/configs/system.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["build", "train", "evaluate"]:
        p = commands.add_parser(command)
        p.add_argument("--all", action="store_true")
        p.add_argument(
            "--experiment", choices=["primary", "combined", "both"], default="both"
        )
    commands.add_parser("status")
    commands.add_parser("serve")
    commands.add_parser("annotations")
    p = commands.add_parser("phrase-pilot")
    p.add_argument("--limit", type=int, default=8)
    p = commands.add_parser("analyse")
    p.add_argument("--audio", required=True)
    p.add_argument("--melody", action="store_true")
    p.add_argument("--experiment", choices=["primary", "combined"])
    p.add_argument("--output")
    p = commands.add_parser("validate-melody")
    p.add_argument("--manifest", required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    if args.command == "status":
        from ragsense.feedback.store import Store
        from ragsense.inference.engine import Engine

        e = Engine(cfg)
        s = Store(cfg, e)
        print(
            json.dumps(
                {
                    "version": cfg["version"],
                    "model": e.head.manifest["architecture"],
                    "classes": len(e.head.labels),
                    "selection": e.head.manifest["selection_metrics"],
                    "calibration": e.calibration,
                    "feedback": s.state(),
                },
                indent=2,
            )
        )
        return
    if args.command == "serve":
        from ragsense.ui.server import serve

        serve(cfg)
        return
    if args.command == "analyse":
        from ragsense.feedback.store import Store
        from ragsense.inference.engine import Engine

        e = Engine(cfg, args.experiment)
        if not args.experiment or args.experiment == cfg["experiment"]:
            store = Store(cfg, e)
            if store.active_path() != e.base:
                e = Engine(cfg, args.experiment, store.active_path())
        result = e.analyse(
            args.audio, args.melody, progress=lambda text: print(text, flush=True)
        )
        if args.output:
            save_json(args.output, result)
        print(
            json.dumps(
                {
                    "analysis_id": result["id"],
                    "model_version": result["model_version"],
                    "decision": result["decision"],
                    "ranking": result["ranking"][:7],
                    "usable_windows": result["usable_windows"],
                    "failed_windows": result["failed_windows"],
                },
                indent=2,
            )
        )
        return
    if args.command == "annotations":
        from ragsense.music.annotations import import_annotations

        print(json.dumps(import_annotations(cfg), indent=2))
        return
    if args.command == "phrase-pilot":
        from ragsense.music.phrases import build_library

        if not 1 <= args.limit <= 8:
            raise ValueError(
                "Pilot is bounded to eight references; independent review precedes corpus-wide melody extraction"
            )
        r = build_library(cfg, args.limit)
        print(json.dumps({k: v for k, v in r.items() if k != "references"}, indent=2))
        return
    if args.command == "validate-melody":
        from ragsense.music.validation import validate

        print(json.dumps(validate(cfg, args.manifest), indent=2))
        return
    if not args.all:
        parser.error("Training/build/external evaluation requires explicit --all")
    experiments = (
        ["primary", "combined"] if args.experiment == "both" else [args.experiment]
    )
    if args.command == "build":
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT / "AI_system/src"),
            OPENBLAS_NUM_THREADS=str(cfg["cpu_threads"]),
            OMP_NUM_THREADS=str(cfg["cpu_threads"]),
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ragsense.features.cache",
                "--experiment",
                "combined",
                "--split",
                "ood_validation",
                "--all",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        from ragsense.music.annotations import import_annotations
        from ragsense.music.phrases import build_library

        print(import_annotations(cfg), flush=True)
        pilot = build_library(cfg, 8)
        print(
            "Phrase pilot:",
            pilot["usable"],
            "usable of",
            pilot["requested"],
            flush=True,
        )
    if args.command in {"build", "train"}:
        from ragsense.models.calibration import fit
        from ragsense.models.ridge import train as ridge
        from ragsense.models.train import train as linear

        for experiment in experiments:
            (ridge if cfg["training"].get("method") == "ridge" else linear)(
                cfg, experiment
            )
            fit(cfg, experiment)
    if args.command in {"build", "evaluate"}:
        from ragsense.evaluation.system import evaluate

        for experiment in experiments:
            report = evaluate(cfg, experiment)
            print(
                json.dumps(
                    {
                        "experiment": experiment,
                        "metrics": report["closed_set_file_metrics"],
                        "decisions": report["decision_counts"],
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
