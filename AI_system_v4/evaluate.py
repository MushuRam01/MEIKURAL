import argparse
import json

import bootstrap  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--limit", type=int)
    parser.add_argument("--space", default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    from meikural.common import artifacts
    from meikural.evaluation import evaluate_controls
    from meikural.llm import LocalModel
    from meikural.registry import Registry
    from meikural.tools import Tools

    active = artifacts() / "active.json"
    choice = args.space or (
        json.loads(active.read_text())["choice"] if active.exists() else "melodic"
    )
    registry = Registry()
    model = LocalModel()
    try:
        result = evaluate_controls(registry, Tools(registry), model, choice, args.limit)
        print(json.dumps(result["summary"], indent=2))
        print("Saved report:", result["output_dir"])
    finally:
        model.unload()


if __name__ == "__main__":
    main()
