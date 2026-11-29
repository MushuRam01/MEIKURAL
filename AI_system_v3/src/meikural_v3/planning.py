"""Reproducible bounded pilot plans and explicit launchers; planning never fits."""

import copy
import json
import subprocess
from pathlib import Path

import numpy as np

from meikural_v3.common import (
    ROOT,
    config,
    digest,
    file_hash,
    freeze_json,
    output,
    save_json,
    sources,
    writer,
)
from meikural_v3.data import Registry, prepare
from meikural_v3.training import role_groups


def pilot_plan(cfg, prepare_features=False):
    registry = Registry(cfg)
    grouped = {
        role: role_groups(registry, role)
        for role in ("fit", "selection", "calibration_fit")
    }
    labels = sorted(
        set.intersection(
            *[
                {rows[0]["label_id"] for rows in groups.values()}
                for groups in grouped.values()
            ]
        )
    )
    labels = [
        label
        for label in labels
        if sum(rows[0]["label_id"] == label for rows in grouped["fit"].values()) >= 2
    ][:8]
    if len(labels) < 2:
        raise ValueError(
            "Pilot requires two concepts with independent fit/selection/calibration parents"
        )
    chosen = []
    for role, groups in grouped.items():
        for label in labels:
            options = [
                rows
                for _, rows in sorted(groups.items())
                if rows[0]["label_id"] == label
            ]
            # Include complete parent bags; prefer bounded sources without fragmenting a recording.
            options.sort(
                key=lambda rows: sum(
                    registry.catalog.records[r["inventory_id"]]["duration_seconds"]
                    for r in rows
                )
            )
            for rows in options[: 3 if role == "fit" else 1]:
                chosen.extend(row["inventory_id"] for row in rows)
    for role in (
        "development_unknown",
        "policy_validation",
        "release_audit",
        "unknown_policy",
        "unknown_audit",
    ):
        for _, rows in sorted(role_groups(registry, role).items())[:2]:
            chosen.extend(row["inventory_id"] for row in rows)
    pilot = copy.deepcopy(cfg)
    pilot.update(
        version=cfg["version"] + "_pilot",
        artifact_root=cfg["artifact_root"] + "_pilot",
        smoke=False,
    )
    pilot["perception"]["ensemble_seeds"] = [2026]
    pilot["training"].update(max_epochs=3, early_stop_patience=3)
    root = output(pilot)
    path = root / "episode.json"
    episode = {
        "version": pilot["version"],
        "registry_identity": registry.identity,
        "inventory_ids": sorted(set(chosen)),
        "scope": "bounded_development_pilot_not_full_accuracy",
        "concepts": labels,
    }
    freeze_json(path, episode)
    pilot.update(
        episode_manifest=str(path.relative_to(ROOT)),
        episode_manifest_sha256=file_hash(path),
    )
    freeze_json(root / "config.json", pilot)
    view = Registry(pilot)
    report = {
        "config": str((root / "config.json").relative_to(ROOT)),
        "registry": view.summary(),
        "epochs": 3,
        "seeds": [2026],
        "prepared": False,
    }
    if prepare_features:
        prepare(pilot)
        report["prepared"] = True
    save_json(root / "pilot_plan.json", report)
    return report


def preflight(cfg):
    import torch

    from meikural_v3.features import Features
    from meikural_v3.sampling import parent_batches

    registry = Registry(cfg)
    registry.assert_external_stable()
    groups = role_groups(registry, "fit")
    batches, _ = parent_batches(groups, cfg["train_groups_per_step"], cfg["seed"])
    valid = sum(
        len({groups[k][0]["label_id"] for k in batch}) > 1
        and len({groups[k][0]["label_id"] for k in batch}) < len(batch)
        for batch in batches
    )
    if not valid or (
        not role_groups(registry, "selection") and not cfg.get("fixed_epoch_refit")
    ):
        raise ValueError("No usable contrastive or model-selection support")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA profile unavailable")
    features = Features(cfg, registry)
    covered = sum(
        features.receipt_path(r["file_checksum"]).exists() for r in registry.rows
    )
    preparation_path = output(cfg) / "preparation.json"
    preparation = (
        json.loads(preparation_path.read_text()) if preparation_path.exists() else {}
    )
    complete = bool(
        preparation.get("complete")
        and not preparation.get("limited")
        and not preparation.get("failures")
        and preparation.get("identity") == registry.identity
        and preparation.get("feature_protocol") == features.protocol
        and {r["inventory_id"] for r in preparation.get("results", [])}
        == set(registry.by_id)
    )
    return {
        "version": cfg["version"],
        "registry": registry.summary(),
        "contrastive_batches": valid,
        "feature_receipts_present": covered,
        "feature_receipts_needed": len(registry.rows),
        "full_preparation_complete": complete,
        "reviewed_tasks": cfg["reviewed_annotations"] is not None,
        "encoder_mode": "lora"
        if cfg["perception"].get("mert_lora", {}).get("enabled")
        else "frozen",
        "core_preflight": "passed",
        "limitations": [
            "Preflight is not training, full cache validation, accuracy or musical validation"
        ],
    }


def plan_lora(cfg, from_release=None):
    from meikural_v3.training import load

    adapted = copy.deepcopy(cfg)
    adapted.update(
        version=cfg["version"] + "_lora",
        artifact_root=cfg["artifact_root"] + "_lora",
        train_window_limit=2,
        train_assets_per_group=1,
    )
    adapted["perception"]["mert_lora"] = {
        "enabled": True,
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "last_layers": 4,
        "rotary_cache_precision": "float32",
        "encoder_config": "AI_system/configs/encoder.json",
        "encoder_config_sha256": file_hash(ROOT / "AI_system/configs/encoder.json"),
    }
    if from_release:
        folder = Path(from_release).resolve()
        manifest = json.loads((folder / "release.json").read_text())
        load(manifest["config"], folder)
        adapted["warm_start_release"] = {
            "path": str(folder),
            "release_sha256": file_hash(folder / "release.json"),
        }
        adapted.update(
            version=adapted["version"] + "_warm",
            artifact_root=adapted["artifact_root"] + "_warm",
        )
    path = output(adapted) / "config.json"
    freeze_json(path, adapted)
    return {
        "config": str(path.relative_to(ROOT)),
        "backbone": "pinned MERT with real last-four-layer query/value LoRA",
        "pretrained_base_modified": False,
        "training_started": False,
    }


def plan_ablations(cfg):
    profiles = []
    for name, streams in (
        ("acoustic", [True, False, False]),
        ("melody_rhythm", [False, True, True]),
    ):
        trial = copy.deepcopy(cfg)
        trial.update(
            version=cfg["version"] + "_" + name,
            artifact_root=cfg["artifact_root"] + "_" + name,
        )
        trial["perception"]["streams"] = streams
        trial["perception"]["ensemble_seeds"] = [2026]
        path = output(trial) / "config.json"
        freeze_json(path, trial)
        profiles.append(str(path.relative_to(ROOT)))
    return {
        "profiles": profiles,
        "fitting_started": False,
        "selection_policy": "Predeclared comparisons on identical roles; no external-label choice",
    }


def plan_refit(cfg, from_release, replacement_config):
    """Retire old development roles only after a new protected test is supplied."""
    from ragsense.evaluation.handpicked import protected_config
    from ragsense.feedback.screen import screen

    from meikural_v3.engine import Engine
    from meikural_v3.training import load

    folder = Path(from_release).resolve()
    manifest = json.loads((folder / "release.json").read_text())
    load(manifest["config"], folder)
    if (
        manifest["smoke"]
        or manifest.get("limited_experiment")
        or manifest["config"].get("fixed_epoch_refit")
        or not manifest["selection_groups"]
    ):
        raise ValueError(
            "A full development release is required before fixed-epoch refitting"
        )
    source_path = Path(replacement_config).resolve()
    source = json.loads(source_path.read_text())
    _, _, protection = protected_config(source)
    if source["version"] in ("handpicked_v1", "handpicked_v2"):
        raise ValueError(
            "Supply the new separately handpicked test, not the exposed development set"
        )
    production = copy.deepcopy(manifest["config"])
    for field in (
        "role_overlay",
        "role_overlay_sha256",
        "episode_manifest",
        "episode_manifest_sha256",
        "warm_start_release",
    ):
        production.pop(field, None)
    registry = Registry(production)
    production.update(
        version=cfg["version"] + "_source_refit",
        artifact_root=cfg["artifact_root"] + "_source_refit",
        fixed_epoch_refit=True,
    )
    root = output(production)
    engine = Engine(manifest["config"], folder)
    screens = []
    for asset in protection["assets"]:
        result = screen(asset["source_path"], engine, root / "replacement_screens")
        if result["status"] not in ("screened_learning_candidate", "existing_training"):
            raise ValueError(
                "Replacement test is exposed/protected/unresolved: " + result["reason"]
            )
        screens.append(result)
    overlay = {
        "version": production["version"],
        "scope": "fixed_epoch_source_refit",
        "base_registry_identity": registry.identity,
        "assignments": {row["evidence_group"]: "fit" for row in registry.rows},
        "exclude_groups": protection["excluded_evidence_groups"],
        "retired_roles": ["selection", "calibration_fit", "development_unknown"],
        "limitation": "Source development pool refit; old handpicked/final sources remain excluded. Previous internal metrics do not evaluate this release.",
    }
    overlay_path = root / "roles.json"
    freeze_json(overlay_path, overlay)
    protection_path = ROOT / source["output_root"] / "protection.json"
    production.update(
        role_overlay=str(overlay_path.relative_to(ROOT)),
        role_overlay_sha256=file_hash(overlay_path),
        replacement_test={
            "config": str(source_path),
            "config_sha256": file_hash(source_path),
            "protection": str(protection_path),
            "protection_sha256": file_hash(protection_path),
        },
    )
    epochs = []
    for member in manifest["models"]:
        history = json.loads(
            (folder / f"seed_{member['seed']}/history.json").read_text()
        )
        epochs.append(
            max(
                history,
                key=lambda row: (row["macro_recall"], row["accuracy"], -row["epoch"]),
            )["epoch"]
        )
    production["training"]["max_epochs"] = max(1, int(np.median(epochs)))
    freeze_json(root / "config.json", production)
    view = Registry(production)
    return freeze_json(
        root / "refit_plan.json",
        {
            "config": str((root / "config.json").relative_to(ROOT)),
            "registry": view.summary(),
            "fixed_epochs": production["training"]["max_epochs"],
            "source_epoch_choices": epochs,
            "replacement_audit": digest(protection),
            "screened_test_assets": len(screens),
            "new_test_predictions_opened": False,
            "training_started": False,
        },
    )


def pipeline(cfg_path=None, stage="core", execute=False):
    cfg = config(cfg_path)
    runtime = str(
        Path(cfg_path).resolve()
        if cfg_path
        else ROOT / "AI_system_v3/configs/system.json"
    )
    prefix = [
        str(ROOT / ".venv/bin/python3"),
        str(ROOT / "AI_system_v3/run.py"),
        "--config",
        runtime,
    ]
    stages = {
        "core": [
            ["preflight"],
            ["prepare", "--all"],
            ["evaluate-controls", "--all"],
            ["train", "--all", "--resume"],
            ["memory"],
            ["calibrate"],
            ["evaluate", "--role", "selection", "--all"],
            ["evaluate", "--role", "calibration_fit", "--all"],
        ],
        "external": [["freeze-handpicked"], ["evaluate-handpicked", "--all"]],
        "open-world": [
            ["train-novelty", "--all"],
            ["fit-policy"],
            ["evaluate-open-world", "--audit"],
        ],
        "tasks": [
            ["evaluate-tasks", "--role", "selection"],
            ["evaluate-tasks", "--role", "release_audit"],
        ],
        "llm": [["evaluate-llm", "--all"]],
    }
    if cfg.get("fixed_epoch_refit"):
        stages["core"] = [
            ["preflight"],
            ["prepare", "--all"],
            ["train", "--all", "--resume"],
            ["memory"],
        ]
        if stage not in ("core", "external"):
            raise ValueError(
                "Fixed refit has no internal calibration/selection/audit roles; use explicit replacement-test evaluation"
            )
    if stage not in stages and stage != "all":
        raise ValueError("Unknown pipeline stage")
    commands = [
        prefix + command
        for name in (stages if stage == "all" else [stage])
        for command in stages[name]
    ]
    report = {
        "stage": stage,
        "execute": execute,
        "commands": commands,
        "config_sha256": file_hash(runtime),
        "source": digest(sources()),
    }
    if not execute:
        return report
    unavailable = []
    with writer(output(cfg) / ".pipeline.lock"):
        for i, command in enumerate(commands):
            save_json(
                output(cfg) / "pipeline_status.json",
                dict(report, running=i, state="running"),
            )
            log = output(cfg) / "pipeline_logs" / f"{stage}_{i:02d}.log"
            log.parent.mkdir(exist_ok=True)
            print(f"Running {command[4:]} — log: {log}", flush=True)
            try:
                with log.open("w") as stream:
                    subprocess.run(
                        command,
                        cwd=ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                text = log.read_text()
                result = json.loads(text[text.rfind("\n{") + 1 :])
                if result.get("status") in (
                    "unavailable",
                    "incomplete_service_or_grounding",
                ):
                    unavailable.append(
                        {"command": command[4:], "status": result["status"]}
                    )
            except (subprocess.CalledProcessError, ValueError):
                save_json(
                    output(cfg) / "pipeline_status.json",
                    dict(report, state="failed", failed=i, log=str(log)),
                )
                raise
        result = dict(
            report,
            state="completed_with_unavailable_capabilities"
            if unavailable
            else "complete",
            unavailable=unavailable,
        )
        save_json(output(cfg) / "pipeline_status.json", result)
    return result
