"""Explicit user-launched preparation/training campaign and read-only readiness."""

import argparse
import gc
import json
import subprocess
import sys

from meikural.common import ROOT, artifacts, config, models_root, music_state, save_json


def ingest_available_books():
    from meikural.knowledge import Knowledge

    books = Knowledge()
    path = ROOT / "data/v4/knowledge/inbox/the_raga_guide.txt"
    result = []
    if path.exists():
        result.append(
            books.ingest_text(
                path,
                "The Raga Guide: A Survey of 74 Hindustani Ragas (supplied text)",
                "bor_raga_guide_text",
            )
        )
    result.append(books.ingest_web_text())
    labels = [
        r
        for r in json.loads((ROOT / "data/v4/labels.json").read_text())
        if r["fitting_assets"] > 0
    ]
    result.append(books.seed_links(labels))
    return result


def readiness():
    from meikural.knowledge import Knowledge
    from meikural.registry import Registry
    from meikural.spaces import Geometry

    registry = Registry()
    spaces = Geometry(registry).spaces()
    books = Knowledge()
    with books.connect() as db:
        sources = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        reviewed = db.execute(
            "SELECT COUNT(*) FROM raag_rules WHERE review_status='reviewed'"
        ).fetchone()[0]
    cached = list((registry.state["folder"] / "recordings").glob("*/COMPLETE.json"))
    trained = [s for s in spaces if s["kind"] == "trained_cnn"]
    training_ids = {
        r["performance_id"]
        for r in registry.state["rows"]
        if r["role"] in {"fit", "selection"}
    }
    cached_ids = {p.parent.name for p in cached}
    training_missing = training_ids - cached_ids
    return {
        "version": config()["version"],
        "music_protocol": registry.state["protocol"],
        "prepared_assets": len(cached),
        "development_assets": 1802,
        "training_assets": len(training_ids),
        "training_assets_prepared": len(training_ids & cached_ids),
        "training_inputs_complete": not training_missing,
        "all_development_inputs_complete": len(cached) == 1802,
        "encoders": spaces,
        "trained_dimensions": [s["choice"] for s in trained],
        "source_books": sources,
        "reviewed_rules": reviewed,
        "vlm_weights_present": (artifacts() / "llm_weights/verified.json").exists(),
        "full_training_complete": len(trained) == 5,
        "recognition_status": "experimental; no blind accuracy or calibrated acceptance claim",
        "blockers": (
            ["Fitting/selection music preparation incomplete"]
            if training_missing
            else []
        )
        + (["Five CNNs not all trained/indexed"] if len(trained) < 5 else [])
        + (
            ["Musical rules/notation not independently reviewed"]
            if not reviewed
            else []
        ),
    }


def tiny_fit(state):
    """Real two-class memorisation gate, executed only by the user-launched train command."""
    import numpy as np
    import torch

    from meikural.encoder import Encoder
    from meikural.training import groups, records

    fitting = groups(records(state, {"fit"}, allow_missing=True))
    pair = []
    for g in fitting:
        if not pair or g["label"] != pair[0]["label"]:
            pair.append(g)
        if len(pair) == 2:
            break
    if len(pair) < 2:
        raise ValueError("Tiny-fit gate needs two fitting classes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(config()["seed"])
    model = Encoder(64, 2, 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    labels = [g["label"] for g in pair]
    accuracy = 0
    losses = []
    for step in range(60):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = 0
        for i, g in enumerate(pair):
            _, score = model_forward_one(model, g["chunks"][0], device)
            term = torch.nn.functional.cross_entropy(
                score, torch.tensor([i], device=device)
            )
            (term / 2).backward()
            loss += float(term.detach()) / 2
        if any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        ):
            raise ValueError("Tiny-fit nonfinite gradients")
        opt.step()
        losses.append(loss)
        model.eval()
        with torch.inference_mode():
            accuracy = float(
                np.mean(
                    [
                        int(
                            model_forward_one(model, g["chunks"][0], device)[1].argmax()
                        )
                        == i
                        for i, g in enumerate(pair)
                    ]
                )
            )
        if accuracy == 1 and loss < 0.1:
            break
    report = {
        "status": "passed" if accuracy == 1 else "failed",
        "updates": step + 1,
        "loss": losses,
        "fitting_accuracy": accuracy,
        "fitting_parent_ids": [g["group"] for g in pair],
        "labels": labels,
        "scope": "two-class memorisation mechanics, not generalisation",
    }
    del model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if accuracy != 1:
        raise ValueError("Tiny fit failed; full sweep refused")
    return report


def model_forward_one(model, chunk, device):
    import torch

    from meikural.preprocessing import load_payload

    data = load_payload(chunk["feature_path"], chunk["feature_sha256"])
    return model(
        torch.from_numpy(data["stft"].astype("float32"))[None, None].to(device),
        torch.from_numpy(data["valid_frames"])[None].to(device),
    )


def main():
    parser = argparse.ArgumentParser(
        description="V4 explicit preparation and five-dimension CNN campaign"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--embedding-dim", type=int, choices=[64, 128, 256, 512, 1024])
    parser.add_argument(
        "--ablate", type=int, nargs="+", choices=[64, 128, 256, 512, 1024]
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Skip music preparation; training still validates all required existing inputs",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--full-controls",
        action="store_true",
        help="Also run the slower local VLM and comparative controls",
    )
    args = parser.parse_args()
    if args.embedding_dim and args.ablate:
        parser.error("Choose --embedding-dim or --ablate")
    from scripts.prepare_dataset import writer

    campaign = (
        artifacts()
        / ("smoke_campaign" if args.smoke else "campaign")
        / config()["version"]
    )
    if args.embedding_dim and not args.prepare_only and not args.smoke:
        campaign /= f"D{args.embedding_dim}"
    campaign.mkdir(parents=True, exist_ok=True)
    with writer(campaign / ".lock"):
        import torch

        if not args.prepare_only and not args.smoke and not torch.cuda.is_available():
            raise RuntimeError(
                "Full V4 training requires CUDA; use preparation-only or bounded smoke on CPU"
            )
        state = music_state()
        save_json(
            campaign / "environment.json",
            {
                "python": sys.version,
                "config": config(),
                "protocol": state["protocol"],
                "dataset": state["header"]["identity"],
            },
        )
        if not args.reuse_existing:
            command = [
                sys.executable,
                str(ROOT / "AI_system_v4/scripts/prepare_music.py"),
                "--all",
            ]
            if args.smoke:
                fit = {
                    r["label_id"]
                    for r in state["rows"]
                    if r["role"] == "fit" and r["duration_seconds"] < 45
                }
                known = [
                    r
                    for r in state["rows"]
                    if r["role"] == "selection"
                    and r["label_id"] in fit
                    and r["duration_seconds"] < 45
                ]
                concepts = sorted({r["label_id"] for r in known})[:2]
                chosen = []
                for label in concepts:
                    for role in ("fit", "selection"):
                        chosen.append(
                            next(
                                r["performance_id"]
                                for r in state["rows"]
                                if r["label_id"] == label
                                and r["role"] == role
                                and r["duration_seconds"] < 45
                            )
                        )
                if len(chosen) != 4:
                    raise ValueError(
                        "Cannot construct independent two-class smoke scope"
                    )
                command = command[:-1] + ["--limit", "4"]
                for pid in chosen:
                    command += ["--performance-id", pid]
            command += ["--roles", "fit", "selection"]
            subprocess.run(command, check=True)
        books = ingest_available_books()
        save_json(campaign / "books.json", books)
        if args.prepare_only:
            report = readiness()
            save_json(campaign / "readiness.json", report)
            print(json.dumps(report, indent=2))
            return
        import torch

        from meikural.geometry import index_release
        from meikural.training import FeatureStore, train_dimension

        store = FeatureStore(config()["encoder"]["feature_cache_gib"])

        results = []
        failures = []
        with writer(artifacts() / ".gpu.lock"):
            gate = campaign / "tiny_fit.json"
            if not gate.exists():
                save_json(gate, tiny_fit(state))
            dimensions = args.ablate or (
                [args.embedding_dim]
                if args.embedding_dim
                else ([64] if args.smoke else config()["encoder"]["dimensions"])
            )
            for dimension in dimensions:
                try:
                    report = train_dimension(
                        state,
                        dimension,
                        epochs=1 if args.smoke else None,
                        smoke=args.smoke,
                        store=store,
                    )
                    if not args.smoke:
                        report["index"] = index_release(state, dimension, store=store)
                    results.append(report)
                except (ValueError, RuntimeError, OSError) as error:
                    failures.append({"dimension": dimension, "error": str(error)})
                    print("FAILED", dimension, str(error), flush=True)
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                save_json(
                    campaign / "sweep.json",
                    {
                        "results": results,
                        "failures": failures,
                        "scope": "smoke" if args.smoke else "full",
                    },
                )
        if results and not args.smoke:
            complete = []
            for folder in (models_root()).glob("D*"):
                if (folder / "COMPLETE.json").exists() and (
                    folder / "index.json"
                ).exists():
                    complete.append(json.loads((folder / "metrics.json").read_text()))
            best = max(
                complete,
                key=lambda r: (r["selection"]["macro_recall"], r["selection"]["top1"]),
            )
            save_json(
                artifacts() / "active.json",
                {
                    "choice": f"D{best['dimension']}",
                    "criterion": "grouped selection macro recall, then top1",
                    "scope": "development selection",
                },
            )
        # Encoder selection/index metrics run above; language-model controls are optional.
        llm = {"state": "deferred_use_full_controls"}
        del store
        gc.collect()
        if args.full_controls:
            from meikural.llm import LocalModel
            from meikural.orchestrator import Orchestrator
            from meikural.registry import Registry
            from meikural.tools import Tools

            registry = Registry()
            model = LocalModel()
            pid = next(r["performance_id"] for r in state["rows"] if r["role"] == "fit")
            try:
                llm = Orchestrator(Tools(registry), model).run(
                    pid,
                    "Inspect available capabilities and one source-backed acoustic observation; abstain on identity unless supported.",
                )
                save_json(campaign / "llm_check.json", llm)
                if results and not args.smoke:
                    from meikural.evaluation import evaluate_controls

                    active = json.loads((artifacts() / "active.json").read_text())[
                        "choice"
                    ]
                    comparison = evaluate_controls(
                        registry, Tools(registry), model, active
                    )
                    save_json(campaign / "control_summary.json", comparison["summary"])
            finally:
                model.unload()
        report = readiness()
        report["sweep_failures"] = failures
        report["llm_runtime_state"] = llm.get("state")
        save_json(campaign / "readiness.json", report)
        print(json.dumps(report, indent=2))
        if failures:
            raise SystemExit(1)
