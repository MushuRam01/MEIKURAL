"""Explicit setup, bounded preparation and complete fitting-only encoder indexing."""

import argparse
import json

import bootstrap  # noqa: F401
from meikural import pretrained
from meikural.common import artifacts
from meikural.registry import Registry
from scripts.prepare_dataset import writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["download", "status", "prepare", "prepare-selection", "index"],
    )
    parser.add_argument("--encoder", choices=pretrained.CHOICES, required=True)
    parser.add_argument("--performance-id")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.action in ("index", "prepare-selection") and not args.all:
        parser.error(
            "Full fitting extraction/index publication requires explicit --all"
        )
    if args.action == "prepare" and not args.performance_id:
        parser.error("Bounded preparation requires --performance-id")
    if args.all and args.action not in ("index", "prepare-selection"):
        parser.error("--all is only valid with index or prepare-selection")
    if args.action == "download":
        result = pretrained.download(args.encoder)
        print(
            json.dumps(
                {"model": result["model"], "verified_files": len(result["files"])},
                indent=2,
            )
        )
        return
    registry = Registry()
    if args.action == "status":
        from meikural.spaces import Geometry

        result = Geometry(registry).encoder_info(args.encoder)
    else:
        with writer(artifacts() / ".gpu.lock"):
            if args.action == "index":
                result = pretrained.build_index(registry, args.encoder)
            elif args.action == "prepare-selection":
                selected = [
                    r for r in registry.state["rows"] if r["role"] == "selection"
                ]
                backend = pretrained.NativeEncoder(args.encoder)
                try:
                    for i, row in enumerate(selected):
                        pretrained.prepare(
                            registry,
                            row["performance_id"],
                            args.encoder,
                            backend=backend,
                        )
                        print(
                            f"{args.encoder}: prepared {i + 1}/{len(selected)} selection assets",
                            flush=True,
                        )
                finally:
                    backend.close()
                result = {
                    "selection_assets": len(selected),
                    "reference_admission": False,
                }
            else:
                arrays, receipt = pretrained.prepare(
                    registry, args.performance_id, args.encoder
                )
                result = {"chunks": len(arrays["chunk_ids"]), "receipt": receipt}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
