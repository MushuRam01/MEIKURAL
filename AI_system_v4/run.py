import argparse
import json

import bootstrap  # noqa: F401


def main():
    parser = argparse.ArgumentParser(
        description="MEIKURAL V4 local investigation studio"
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--prepare-model", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--investigate")
    parser.add_argument(
        "--question",
        default="Investigate the recording with actual acoustic and source evidence; report uncertainty.",
    )
    parser.add_argument("--space", default="melodic")
    args = parser.parse_args()
    if args.self_test:
        import subprocess
        import sys

        from meikural.common import ROOT

        raise SystemExit(
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    str(ROOT / "AI_system_v4/tests"),
                    "-q",
                ],
                check=False,
            ).returncode
        )
    if args.prepare_model:
        from meikural.llm import prepare_model

        result = prepare_model()
        print(
            json.dumps(
                {
                    "model_id": result["model_id"],
                    "revision": result["revision"],
                    "verified_files": len(result["files"]),
                },
                indent=2,
            )
        )
        return
    if args.status:
        from meikural.pipeline import readiness

        print(json.dumps(readiness(), indent=2))
        return
    if args.investigate:
        from meikural.llm import LocalModel
        from meikural.orchestrator import Orchestrator
        from meikural.registry import Registry
        from meikural.tools import Tools

        model = LocalModel()
        try:
            print(
                json.dumps(
                    Orchestrator(Tools(Registry()), model).run(
                        args.investigate, args.question, args.space, print
                    ),
                    indent=2,
                )
            )
        finally:
            model.unload()
        return
    from meikural.common import config
    from meikural.studio import create_app

    app = create_app()
    app.run(
        host="127.0.0.1",
        port=args.port or config()["port"],
        threaded=True,
        use_reloader=False,
        load_dotenv=False,
    )


if __name__ == "__main__":
    main()
