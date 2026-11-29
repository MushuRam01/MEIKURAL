"""Run V3 directly from the checkout without changing earlier installations."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "AI_system_v3/src"),
    str(ROOT / "AI_system_v2/src"),
    str(ROOT / "AI_system/src"),
]

from meikural_v3.cli import main as full_main


class OffloadedModel:
    def __init__(self, model, device):
        self.model, self.device = model, device

    def __getattr__(self, name):
        return getattr(self.model, name)

    def eval(self):
        self.model.eval()
        return self

    def __call__(self, *args, **kwargs):
        import torch

        try:
            self.model.to(self.device)
            return self.model(*args, **kwargs)
        finally:
            self.model.cpu()
            torch.cuda.empty_cache()


@contextmanager
def inference_memory():
    from meikural_v3 import training

    original = training.load

    def offloaded_load(cfg, base=None, device="cpu"):
        models, release = original(cfg, base, "cpu")
        if str(device).startswith("cuda"):
            models = [OffloadedModel(model, device) for model in models]
        return models, release

    # Existing aliases and imports made during serving must share the same loader.
    def replace(before, after):
        for name, module in list(sys.modules.items()):
            if (
                name.startswith("meikural_v3.")
                and getattr(module, "load", None) is before
            ):
                module.load = after

    replace(original, offloaded_load)
    try:
        yield
    finally:
        replace(offloaded_load, original)


def main():
    # Repair command dispatch without changing the frozen training/inference package.
    preview = argparse.ArgumentParser(add_help=False)
    preview.add_argument("--config")
    preview.add_argument("command", nargs="?")
    args, _ = preview.parse_known_args()
    if args.command not in ("memory", "calibrate", "evaluate") or any(
        flag in sys.argv[1:] for flag in ("-h", "--help")
    ):
        if args.command in (
            "serve",
            "analyse",
            "ask",
            "status",
            "evaluate-llm",
            "fit-policy",
            "evaluate-open-world",
            "evaluate-handpicked",
            "evaluate-tasks",
        ):
            with inference_memory():
                return full_main()
        return full_main()
    parser = argparse.ArgumentParser(
        description="V3 evaluation without duplicate GPU models"
    )
    parser.add_argument("--config")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("memory")
    sub.add_parser("calibrate")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument(
        "--role",
        choices=["selection", "calibration_fit", "development_unknown"],
        default="selection",
    )
    mode = evaluate.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--limit", type=int)
    args = parser.parse_args()

    from meikural_v3 import evaluation
    from meikural_v3.common import config
    from meikural_v3.learning import active_path

    cfg = config(args.config)
    base = active_path(cfg)
    effective = json.loads((base / "release.json").read_text())["config"]
    if any(effective.get(k) != v for k, v in cfg.items() if k != "version"):
        raise ValueError("Candidate runtime settings differ from base profile")
    with inference_memory():
        if args.command == "memory":
            result = evaluation.build_memory(effective, base)
        elif args.command == "calibrate":
            result = evaluation.calibrate(effective, base)
        else:
            result = evaluation.evaluate(effective, args.role, base, limit=args.limit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
