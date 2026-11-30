"""Run the unchanged V4 Studio workflow on protected audio; export complete HTML reports.

Usage: .venv/bin/python3 -u v4_eval.py
Stop Studio/training first. Results resume automatically under AI_system_v4/artifacts/handpicked_v4_eval/.
Timeout is an external supervisor limit, not a pipeline setting; use --timeout 0 to disable it.
"""

import argparse
import fcntl
import hashlib
import html
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "AI_system_v4/artifacts/handpicked_v4_eval"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(value)
    tmp.replace(path)


def render(value):
    if isinstance(value, dict):
        return (
            "<dl>"
            + "".join(
                "<dt>"
                + html.escape(str(k).replace("_", " "))
                + "</dt><dd>"
                + render(v)
                + "</dd>"
                for k, v in value.items()
            )
            + "</dl>"
        )
    if isinstance(value, (list, tuple)):
        return (
            "<ol>" + "".join("<li>" + render(v) + "</li>" for v in value) + "</ol>"
            if value
            else "<em>None recorded</em>"
        )
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return render(parsed)
        except ValueError:
            pass
    return (
        "<p>"
        + html.escape(str(value) if value is not None else "Not available").replace(
            "\n", "<br>"
        )
        + "</p>"
    )


def page(title, body):
    return (
        '<!doctype html><html><head><meta charset="utf-8"><title>'
        + html.escape(title)
        + "</title><style>body{font:16px system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#173f3d}h1,h2{margin-top:32px}dt{font-weight:bold;margin-top:14px}dd{margin:0 0 12px 22px}li{margin:8px 0}p{white-space:normal;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}td,th{padding:12px;border:1px solid #ccd8d1;text-align:left}img{max-width:100%}details{border-top:1px solid #ccd8d1;padding:14px 0}.warning{background:#fff1cd;padding:16px}</style></head><body>"
        + body
        + "</body></html>"
    )


def worker(args):
    sys.path.insert(0, str(ROOT / "AI_system_v4"))
    import bootstrap  # noqa: F401
    from meikural.llm import LocalModel
    from meikural.orchestrator import Orchestrator
    from meikural.registry import Registry
    from meikural.tools import Tools

    model = LocalModel()
    tools = None
    began = time.monotonic()
    try:
        registry = Registry()
        pid = registry.register(Path(args.audio))
        print("Preparing protected query:", pid, flush=True)
        registry.prepare(pid, progress=lambda s: print(s, flush=True))
        tools = Tools(registry)
        tools.geo.prepare_encoder(
            pid, args.encoder, progress=lambda s: print(s, flush=True)
        )
        result = Orchestrator(tools, model).run(
            pid,
            args.question,
            args.encoder,
            lambda s: print(s, flush=True),
            allow_user_input=False,
            full_coverage=args.mode == "full",
            initial_knowledge=True,
        )
        payload = {
            "result": result,
            "artifacts": tools.artifact_map,
            "total_seconds_including_preparation": time.monotonic() - began,
        }
    except Exception:  # noqa: BLE001 -- Preserve every failed case and continue the independent evaluation.
        payload = {
            "result": {
                "state": "runner_error",
                "report": {
                    "status": "unavailable",
                    "conclusion": traceback.format_exc(),
                },
            },
            "artifacts": tools.artifact_map if tools else {},
            "total_seconds_including_preparation": time.monotonic() - began,
        }
    finally:
        model.unload()
    atomic(Path(args.payload), pickle.dumps(payload))


def write_report(folder, meta, payload):
    result = payload["result"]
    body = "<h1>" + html.escape(meta["recording"]) + "</h1>"
    body += render(meta)
    body += "<h2>Outcome</h2>" + render(
        result.get("report", {"conclusion": "No final report"})
    )
    body += '<p class="warning">Folder raag is a user-provided whole-recording evaluation annotation. It was not supplied as an inference label or candidate restriction. Similarities are not probabilities. This previously explored set is external development evaluation, not a pristine blind test.</p>'
    body += "<h2>Coverage and initial knowledge</h2>" + render(
        {
            k: result.get(k)
            for k in (
                "state",
                "coverage",
                "knowledge_initial",
                "elapsed_seconds",
                "tool_calls",
                "dispatch_count",
                "verification",
            )
        }
    )
    body += "<h2>Measured plots and files</h2>"
    for aid, artifact in payload.get("artifacts", {}).items():
        path = Path(artifact["path"])
        link = html.escape(os.path.relpath(path, folder), quote=True)
        body += (
            '<p><a href="'
            + link
            + '">'
            + html.escape(aid + " · " + artifact.get("kind", "file"))
            + "</a></p>"
        )
        if artifact.get("kind") == "image":
            body += '<img src="' + link + '" alt="Measured evidence plot">'
        elif artifact.get("kind") == "audio":
            body += '<audio controls src="' + link + '"></audio>'
    body += "<h2>Complete evidence</h2>"
    for eid, entry in result.get("evidence", {}).items():
        body += (
            "<details><summary>"
            + html.escape(
                eid + " · " + entry.get("agent", "") + " · " + entry.get("tool", "")
            )
            + "</summary>"
            + render(entry)
            + "</details>"
        )
    body += "<h2>Complete agent conversation and errors</h2>"
    for i, entry in enumerate(result.get("trace", []), 1):
        body += (
            "<details><summary>Step "
            + str(i)
            + " · "
            + html.escape(entry.get("role", entry.get("name", "event")))
            + "</summary>"
            + render(entry)
            + "</details>"
        )
    body += "<h2>All remaining investigation fields</h2>" + render(
        {k: v for k, v in result.items() if k not in ("evidence", "trace", "report")}
    )
    body += "<h2>Runtime</h2>" + render(
        {
            "total_seconds_including_preparation": payload.get(
                "total_seconds_including_preparation"
            ),
            "console_log": "console.txt",
        }
    )
    atomic(folder / "report.html", page(meta["recording"], body).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data/test_ver1_handpicked"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Maximum seconds per case including preparation; 0 means unlimited",
    )
    parser.add_argument("--limit", type=int, help="First N recordings only")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the frozen case roster without inference",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--audio", help=argparse.SUPPRESS)
    parser.add_argument("--encoder", help=argparse.SUPPRESS)
    parser.add_argument("--mode", help=argparse.SUPPRESS)
    parser.add_argument("--payload", help=argparse.SUPPRESS)
    parser.add_argument("--question", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.timeout < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Use timeout >= 0 and limit >= 1")
    files = sorted(
        p
        for p in args.input.resolve().rglob("*")
        if p.is_file()
        and p.suffix.lower()
        in {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}
    )
    if args.limit:
        files = files[: args.limit]
    if not files:
        parser.error("No test audio found")
    question = (ROOT / "AI_system_v4/prompts/default_question.txt").read_text().strip()
    roster = [
        {
            "audio": str(p),
            "relative": str(p.relative_to(args.input.resolve())),
            "folder_raag": str(p.parent.relative_to(args.input.resolve())),
            "sha256": sha(p),
        }
        for p in files
    ]
    if args.list:
        for item in roster:
            print(item["relative"])
        print(
            f"{len(roster)} recordings × 4 conditions = {len(roster) * 4} investigations"
        )
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".runner.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("An evaluation is already running in this output directory")
    gpu_path = ROOT / "AI_system_v4/artifacts/.gpu.lock"
    with gpu_path.open("a") as gpu:
        try:
            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(
                "Release Qwen GPU memory/stop Studio and training before evaluation"
            )
        fcntl.flock(gpu, fcntl.LOCK_UN)
    sources = (
        [Path(__file__).resolve()]
        + sorted((ROOT / "AI_system_v4/meikural").glob("*.py"))
        + sorted((ROOT / "AI_system_v4/prompts").glob("*.txt"))
        + [
            ROOT / "AI_system_v4/configs/system.json",
            ROOT / "AI_system_v4/configs/pretrained.json",
            ROOT / "data/v4/knowledge/knowledge.sqlite",
        ]
    )
    identity = hashlib.sha256(
        pickle.dumps(
            (roster, [(str(p), sha(p)) for p in sources], question, args.timeout)
        )
    ).hexdigest()[:16]
    run = args.output / identity
    run.mkdir(exist_ok=True)
    atomic(
        run / "roster.txt",
        (
            "\n".join(
                f"{r['folder_raag']} · {r['relative']} · SHA256 {r['sha256']}"
                for r in roster
            )
            + "\n"
        ).encode(),
    )
    atomic(run / "question.txt", question.encode())
    rows = []

    def index():
        body = (
            "<h1>V4 handpicked evaluation</h1><p>Sequential protected queries. Four conditions per recording. Open individual reports for complete readable evidence and traces. Failed/timed-out runs remain failures.</p><p>Per-case supervisor limit: "
            + (
                "unlimited"
                if not args.timeout
                else str(args.timeout) + " seconds including preparation"
            )
            + "</p><table><tr><th>Folder raag</th><th>Recording</th><th>Encoder</th><th>Mode</th><th>State</th><th>Report</th></tr>"
        )
        for meta, folder, state in rows:
            body += (
                "<tr>"
                + "".join(
                    "<td>" + html.escape(str(meta[k])) + "</td>"
                    for k in ("folder_raag", "recording", "encoder", "mode")
                )
                + "<td>"
                + html.escape(state)
                + '</td><td><a href="'
                + html.escape(os.path.relpath(folder / "report.html", run))
                + '">Open report</a></td></tr>'
            )
        atomic(run / "index.html", page("V4 evaluation", body + "</table>").encode())
        atomic(args.output / "LATEST.txt", str(run / "index.html").encode())
        atomic(
            args.output / "index.html",
            page(
                "Latest V4 evaluation",
                '<h1>V4 evaluation</h1><a href="'
                + identity
                + '/index.html">Open current results</a>',
            ).encode(),
        )

    index()
    print("Results:", run / "index.html", flush=True)
    for number, item in enumerate(roster, 1):
        for encoder in ("culturemert", "muq"):
            for mode in ("normal", "full"):
                folder = run / f"{number:02d}_{item['sha256'][:12]}" / encoder / mode
                folder.mkdir(parents=True, exist_ok=True)
                meta = {
                    "recording": item["relative"],
                    "folder_raag": item["folder_raag"],
                    "encoder": encoder,
                    "mode": mode,
                    "source_sha256": item["sha256"],
                    "supervisor_timeout_seconds": args.timeout,
                }
                payload_path = folder / ".payload.pkl"
                marker = folder / ".finished"
                print(
                    f"[{number}/{len(roster)}] {item['relative']} · {encoder} · {mode}",
                    flush=True,
                )
                if marker.exists() and payload_path.exists():
                    payload = pickle.loads(payload_path.read_bytes())
                else:
                    began = time.monotonic()
                    payload_path.unlink(missing_ok=True)
                    with (folder / "console.txt").open("w") as log:
                        proc = subprocess.Popen(
                            [
                                sys.executable,
                                "-u",
                                str(Path(__file__).resolve()),
                                "--worker",
                                "--audio",
                                item["audio"],
                                "--encoder",
                                encoder,
                                "--mode",
                                mode,
                                "--payload",
                                str(payload_path),
                                "--question",
                                question,
                            ],
                            cwd=ROOT,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        try:
                            proc.wait(timeout=args.timeout or None)
                        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                            import signal

                            try:
                                os.killpg(proc.pid, signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(proc.pid, signal.SIGKILL)
                                proc.wait()
                            if isinstance(error, KeyboardInterrupt):
                                raise
                            atomic(
                                payload_path,
                                pickle.dumps(
                                    {
                                        "result": {
                                            "state": "supervisor_timeout",
                                            "report": {
                                                "status": "unavailable",
                                                "conclusion": "External case timeout including preparation; no successful inference implied.",
                                            },
                                        },
                                        "artifacts": {},
                                        "total_seconds_including_preparation": time.monotonic()
                                        - began,
                                    }
                                ),
                            )
                    if not payload_path.exists():
                        atomic(
                            payload_path,
                            pickle.dumps(
                                {
                                    "result": {
                                        "state": "worker_failed",
                                        "report": {
                                            "status": "unavailable",
                                            "conclusion": f"Worker exited {proc.returncode}; inspect console.txt.",
                                        },
                                    },
                                    "artifacts": {},
                                    "total_seconds_including_preparation": time.monotonic()
                                    - began,
                                }
                            ),
                        )
                    payload = pickle.loads(payload_path.read_bytes())
                write_report(folder, meta, payload)
                atomic(marker, b"completed report; status may be failed\n")
                rows.append((meta, folder, payload["result"].get("state", "unknown")))
                index()
    print("Finished. Open:", run / "index.html", flush=True)


if __name__ == "__main__":
    main()
