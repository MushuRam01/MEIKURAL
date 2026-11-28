import argparse

from meikural_v2.common import config


def main():
    p = argparse.ArgumentParser(
        description="MEIKURAL v2: independently evaluated musical evidence system"
    )
    p.add_argument("--config")
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("audit")
    prep = s.add_parser("prepare")
    prep.add_argument("--all", action="store_true")
    prep.add_argument("--limit", type=int)
    s.add_parser("train")
    s.add_parser("evaluate")
    serve = s.add_parser("serve")
    serve.add_argument("--port", type=int)
    a = s.add_parser("analyse")
    a.add_argument("--audio", required=True)
    args = p.parse_args()
    cfg = config(args.config)
    if args.command == "audit":
        from meikural_v2.data import inventory

        print(inventory(cfg)[1])
    elif args.command == "prepare":
        if not args.all and not args.limit:
            p.error("prepare requires --all or --limit N")
        from meikural_v2.data import prepare

        prepare(cfg, args.limit)
    elif args.command == "train":
        from meikural_v2.train import train

        train(cfg)
    elif args.command == "evaluate":
        from meikural_v2.evaluate import evaluate

        evaluate(cfg)
    elif args.command == "serve":
        from meikural_v2.server import create_app

        create_app(cfg).run(
            host="127.0.0.1",
            port=args.port or cfg["port"],
            debug=False,
            load_dotenv=False,
        )
    else:
        import json

        from meikural_v2.engine import Engine

        print(json.dumps(Engine(cfg).analyse(args.audio), indent=2))
