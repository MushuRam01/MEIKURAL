"""Settings for the current application; historical extraction settings stay frozen."""

import json
import math
from pathlib import Path

from ragsense.common import ROOT


def config(path=None):
    cfg = json.loads(Path(path or ROOT / "AI_system/configs/system.json").read_text())
    if cfg["experiment"] not in {"primary", "combined"} or cfg["device"] not in {
        "auto",
        "cpu",
        "cuda",
    }:
        raise ValueError("Invalid experiment/device")
    if (
        not 0 < cfg["training"]["selection_fraction"] < 1
        or not 0 < cfg["decision"]["maximum_ood_false_known"] < 1
    ):
        raise ValueError("Invalid selection/calibration fraction")
    for section, keys in [
        (
            "training",
            ["epochs", "batch_size", "learning_rate", "scale_floor", "feature_clip"],
        ),
        (
            "decision",
            ["timeline_seconds", "minimum_state_seconds", "minimum_calibration_groups"],
        ),
        ("melody", ["sample_rate", "hop_size", "frame_size", "block_seconds"]),
    ]:
        if any(
            not isinstance(cfg[section][k], (int, float))
            or not math.isfinite(cfg[section][k])
            or cfg[section][k] <= 0
            for k in keys
        ):
            raise ValueError(f"Nonpositive {section} setting")
    if cfg["training"].get("method", "linear") not in {"linear", "ridge"}:
        raise ValueError("Unknown classifier method")
    if any(
        not math.isfinite(v) or v <= 0
        for v in cfg["training"].get("ridge_penalties", [1.0])
    ):
        raise ValueError("Ridge regularisation must be finite and positive")
    if not isinstance(cfg["feedback"]["enabled"], bool):
        raise TypeError("Learning setting must be boolean")
    if (
        not 0 <= cfg["melody"]["voicing_threshold"] <= 1
        or cfg["melody"]["min_frequency"] >= cfg["melody"]["max_frequency"]
    ):
        raise ValueError("Invalid melody range/score floor")
    return cfg


def output(cfg, experiment=None):
    return ROOT / cfg["output_root"] / (experiment or cfg["experiment"])
