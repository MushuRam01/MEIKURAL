import argparse
import json
import time

from meikural_v3.common import ROOT, config, output, save_json


def smoke(cfg, epochs=1):
    """Two trained labels, four fit parents and two untouched selection parents."""
    from meikural_v3.data import Registry
    from meikural_v3.engine import Engine
    from meikural_v3.evaluation import build_memory, evaluate
    from meikural_v3.features import Features
    from meikural_v3.training import fit, role_groups

    if not 1 <= epochs <= 3:
        raise ValueError(
            "Smoke must use 1–3 epochs; full training is a separate command"
        )
    registry = Registry(cfg)
    groups = {role: role_groups(registry, role) for role in ("fit", "selection")}
    labels = sorted({v[0]["label_id"] for v in groups["selection"].values()})
    selected = []
    chosen = []
    for label in labels:
        picks = {}
        for role, minimum in (("fit", 2), ("selection", 1)):
            candidates = [
                [rows[0]]
                for rows in groups[role].values()
                if rows[0]["label_id"] == label
                and "neerajaabhyankar" in rows[0]["source_dataset"]
            ]
            if len(candidates) < minimum:
                break
            picks[role] = candidates[:minimum]
        if len(picks) == 2:
            selected.extend(
                row for batches in picks.values() for batch in batches for row in batch
            )
            chosen.append(label)
        if len(chosen) == 2:
            break
    if len(chosen) != 2:
        raise ValueError("Cannot form bounded real-source smoke without crossing roles")
    tag = "smoke_" + str(time.time_ns())
    cfg = dict(
        cfg, version=tag, artifact_root="AI_system_v3/artifacts/" + tag, smoke=True
    )
    save_json(output(cfg) / "config.json", cfg)
    registry = Registry(cfg)
    extractor = Features(cfg, registry)
    for i, row in enumerate(selected, 1):
        print(f"Smoke preparation {i}/{len(selected)}", flush=True)
        extractor.prepare(row["source_path"], row)
    release = fit(cfg, selected=selected, epochs=epochs, seeds=[2026])
    memory = build_memory(cfg, selected=selected)
    report = evaluate(cfg, role="selection", selected=selected)
    engine = Engine(cfg)
    sample = next(row for row in selected if row["role"] == "selection")
    result = engine.analyse(sample["source_path"])
    from jsonschema import Draft202012Validator

    schema = json.loads(
        (ROOT / "AI_system_v3/schemas/analysis.schema.json").read_text()
    )
    Draft202012Validator(schema).validate(result)
    summary = {
        "version": tag,
        "config": cfg,
        "fit_groups": len(release["fit_groups"]),
        "selection_groups": report["groups"],
        "model_parameters": release["models"][0]["parameters"],
        "epochs": epochs,
        "reference_groups": len(memory["rows"]),
        "evaluation": report,
        "analysis_id": result["analysis_id"],
        "schema_valid": True,
        "accepted_identity": result["decision"]["accepted_identity"],
        "scope": "Bounded real-data optimisation/reload/inference mechanics, not V3 accuracy",
    }
    save_json(output(cfg) / "smoke_report.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="MEIKURAL V3: versioned sequence learning and evidence"
    )
    parser.add_argument("--config")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit")
    sub.add_parser("status")
    sub.add_parser("preflight")
    sub.add_parser("prepare-llm")
    sub.add_parser("serve-llm")
    sub.add_parser("geometry")
    p = sub.add_parser("plan-lora")
    p.add_argument("--from-release")
    sub.add_parser("plan-ablations")
    p = sub.add_parser("plan-refit")
    p.add_argument("--from-release", required=True)
    p.add_argument("--replacement-config", required=True)
    p = sub.add_parser("plan-pilot")
    p.add_argument("--prepare", action="store_true")
    p = sub.add_parser("pipeline")
    p.add_argument(
        "--stage",
        choices=["core", "external", "open-world", "tasks", "llm", "all"],
        default="core",
    )
    p.add_argument("--execute", action="store_true")
    p = sub.add_parser("audit-external")
    p.add_argument("--source-config", required=True)
    p = sub.add_parser("freeze-handpicked")
    p.add_argument("--source-config")
    p = sub.add_parser("evaluate-handpicked")
    p.add_argument("--source-config")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--limit", type=int)
    sub.add_parser("fit-policy")
    p = sub.add_parser("evaluate-open-world")
    p.add_argument("--audit", action="store_true")
    p = sub.add_parser("evaluate-controls")
    p.add_argument("--all", action="store_true", required=True)
    sub.add_parser("annotation-worklist")
    p = sub.add_parser("evaluate-tasks")
    p.add_argument(
        "--role", choices=["selection", "release_audit"], default="selection"
    )
    p = sub.add_parser("evaluate-llm")
    p.add_argument("--all", action="store_true", required=True)
    p = sub.add_parser("prepare")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--limit", type=int)
    p = sub.add_parser("train")
    p.add_argument("--all", action="store_true", required=True)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument(
        "--role",
        choices=["selection", "calibration_fit", "development_unknown"],
        default="selection",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--limit", type=int)
    sub.add_parser("memory")
    sub.add_parser("calibrate")
    p = sub.add_parser("train-novelty")
    p.add_argument("--all", action="store_true", required=True)
    p = sub.add_parser("discover")
    p.add_argument("--experimental-cutoff", type=float)
    p = sub.add_parser("observe")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--authorise-storage", action="store_true", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("--epochs", type=int, default=1)
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int)
    p = sub.add_parser("analyse")
    p.add_argument("--audio", required=True)
    p = sub.add_parser("ask")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.command in ("prepare-llm", "serve-llm"):
        from meikural_v3.local_llm import create_llm_app, prepare_llm

        if args.command == "serve-llm":
            create_llm_app(cfg).run(
                host="127.0.0.1", port=8768, debug=False, load_dotenv=False
            )
            return
        result = prepare_llm(cfg)
    elif args.command == "geometry":
        from meikural_v3.geometry import build_geometry
        from meikural_v3.learning import active_path

        base = active_path(cfg)
        effective = (
            cfg
            if not (base / "release.json").exists()
            else json.loads((base / "release.json").read_text())["config"]
        )
        result = build_geometry(effective, base)
    elif args.command == "plan-refit":
        from meikural_v3.planning import plan_refit

        result = plan_refit(cfg, args.from_release, args.replacement_config)
    elif args.command in ("plan-lora", "plan-ablations"):
        from meikural_v3.planning import plan_ablations, plan_lora

        result = (
            plan_lora(cfg, args.from_release)
            if args.command == "plan-lora"
            else plan_ablations(cfg)
        )
    elif args.command in ("plan-pilot", "preflight", "pipeline"):
        from meikural_v3.planning import pilot_plan, pipeline, preflight

        if args.command == "plan-pilot":
            result = pilot_plan(cfg, args.prepare)
        elif args.command == "preflight":
            result = preflight(cfg)
        else:
            result = pipeline(args.config, args.stage, args.execute)
    elif args.command == "audit-external":
        from meikural_v3.external import audit_external

        result = audit_external(args.source_config)
    elif args.command in ("freeze-handpicked", "evaluate-handpicked"):
        from meikural_v3.external import evaluate_handpicked, freeze_handpicked

        result = (
            freeze_handpicked(cfg, args.source_config)
            if args.command == "freeze-handpicked"
            else evaluate_handpicked(cfg, args.limit, source_config=args.source_config)
        )
    elif args.command in ("fit-policy", "evaluate-open-world"):
        from meikural_v3.policy import evaluate_open_world, fit_policy

        result = (
            fit_policy(cfg)
            if args.command == "fit-policy"
            else evaluate_open_world(cfg, args.audit)
        )
    elif args.command == "evaluate-controls":
        from meikural_v3.controls import evaluate_controls

        result = evaluate_controls(cfg)
    elif args.command in ("annotation-worklist", "evaluate-tasks"):
        from meikural_v3.task_evaluation import annotation_worklist, evaluate_tasks

        result = (
            annotation_worklist(cfg)
            if args.command == "annotation-worklist"
            else evaluate_tasks(cfg, args.role)
        )
    elif args.command == "evaluate-llm":
        from meikural_v3.llm_evaluation import evaluate_llm

        result = evaluate_llm(cfg)
    elif args.command == "audit":
        from meikural_v3.data import audit

        result = audit(cfg)
    elif args.command == "prepare":
        from meikural_v3.data import prepare

        result = prepare(cfg, args.limit)
    elif args.command == "train":
        from meikural_v3.training import fit

        result = fit(cfg, resume=args.resume)
    elif args.command == "smoke":
        result = smoke(cfg, args.epochs)
    elif args.command == "train-novelty":
        from meikural_v3.world import train_novelty

        result = train_novelty(cfg)
    elif args.command == "serve":
        from meikural_v3.server import create_app

        create_app(cfg).run(
            host="127.0.0.1",
            port=args.port or cfg["port"],
            debug=False,
            load_dotenv=False,
        )
        return
    else:
        from meikural_v3.engine import Engine
        from meikural_v3.learning import active_path

        engine = Engine(cfg, active_path(cfg))
        if args.command == "status":
            result = engine.state()
        elif args.command == "analyse":
            result = engine.analyse(args.audio, lambda text: print(text, flush=True))
        elif args.command == "ask":
            from meikural_v3.reasoning import explain

            result = explain(
                engine, engine.saved(args.analysis_id), args.question, args.llm
            )
        elif args.command in ("observe", "discover"):
            from meikural_v3.learning import Ledger
            from meikural_v3.world import discover

            ledger = Ledger(cfg, engine)
            if args.command == "observe":
                ledger.enable(True)
                result = ledger.observe(args.analysis_id)
            else:
                result = discover(cfg, ledger, args.experimental_cutoff)
        else:
            from meikural_v3.evaluation import build_memory, calibrate, evaluate

            if args.command == "memory":
                result = build_memory(engine.cfg, engine.base)
            elif args.command == "calibrate":
                result = calibrate(engine.cfg, engine.base)
            else:
                result = evaluate(engine.cfg, args.role, engine.base, limit=args.limit)
    print(json.dumps(result, indent=2))
