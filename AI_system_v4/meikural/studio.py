"""Loopback-only Studio, sequential jobs and read-only evidence/artifact access."""

import concurrent.futures
import json
import secrets
import shutil
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from meikural.common import ROOT, artifacts, config, json_safe
from meikural.llm import LocalModel
from meikural.registry import Registry
from meikural.tools import Tools


def create_app(registry=None, model=None):
    app = Flask(
        __name__,
        template_folder=str(ROOT / "AI_system_v4/templates"),
        static_folder=str(ROOT / "AI_system_v4/static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = config()["uploads"]["maximum_mib"] * 2**20
    registry = registry or Registry()
    tools = Tools(registry)
    model = model or LocalModel()
    token = secrets.token_urlsafe(32)
    jobs = {}
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    tool_lock = threading.Lock()
    app.extensions["v4"] = {
        "registry": registry,
        "tools": tools,
        "model": model,
        "jobs": jobs,
        "token": token,
        "executor": executor,
    }

    @app.before_request
    def local_only():
        if request.host.split(":")[0] not in (
            "127.0.0.1",
            "localhost",
        ) or request.remote_addr not in ("127.0.0.1", "::1", None):
            abort(403)
        if request.method == "POST" and not secrets.compare_digest(
            request.headers.get("X-V4-Token", ""), token
        ):
            abort(403)

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    @app.errorhandler(TypeError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(FileNotFoundError)
    def unavailable(error):
        return jsonify(error=str(error)), 404

    def submit(fn):
        if any(j["state"] in ("queued", "running") for j in jobs.values()):
            return jsonify(
                error="One job is already running; wait for it to finish"
            ), 409
        jid = uuid.uuid4().hex
        jobs[jid] = {"job_id": jid, "state": "queued", "progress": []}

        def work():
            job = jobs[jid]
            job["state"] = "running"

            def progress(message):
                job["progress"].append(str(message))
                job["progress"] = job["progress"][-100:]

            try:
                with tool_lock:
                    job["result"] = json_safe(fn(progress))
                job["state"] = "complete"
            except Exception as error:  # noqa: BLE001 -- A failed background job must leave the running state.
                job.update(state="failed", error=str(error))

        executor.submit(work)
        return jsonify(job_id=jid), 202

    @app.get("/")
    def index():
        return render_template(
            "studio.html",
            token=token,
            default_question=(ROOT / "AI_system_v4/prompts/default_question.txt")
            .read_text()
            .strip(),
        )

    @app.get("/api/state")
    def state():
        from meikural.pipeline import readiness

        report = readiness()
        choices = {s["choice"]: s for s in report["encoders"]}
        active = artifacts() / "active.json"
        default = (
            json.loads(active.read_text())["choice"] if active.exists() else "melodic"
        )
        report.update(
            encoder_choices=[
                {
                    "choice": choice,
                    "available": choice in choices,
                    "detail": choices.get(choice),
                }
                for choice in [
                    "melodic",
                    "D64",
                    "D128",
                    "D256",
                    "D512",
                    "D1024",
                    "culturemert",
                    "muq",
                ]
            ],
            default_encoder=default,
            recordings=[
                {
                    "performance_id": r["performance_id"],
                    "duration_seconds": r["duration_seconds"],
                    "prepared": (
                        registry.prepared_folder(r["performance_id"]) / "COMPLETE.json"
                    ).exists(),
                }
                for r in registry.rows.values()
                if r["role"]
                not in (
                    "sealed_test",
                    "sealed_ood_test",
                    "sealed_external_test",
                    "sealed_ood_validation_test_reserved",
                    "quarantine",
                )
            ],
        )
        return jsonify(report)

    @app.post("/api/upload")
    def upload():
        file = request.files.get("audio")
        if not file:
            raise ValueError("Choose an audio file")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in (
            ".mp3",
            ".wav",
            ".flac",
            ".ogg",
            ".m4a",
            ".aac",
            ".opus",
            ".aiff",
            ".aif",
            ".wma",
        ):
            raise ValueError("Unsupported audio extension")
        if (
            shutil.disk_usage(artifacts()).free
            < config()["uploads"]["minimum_free_gib"] * 2**30
        ):
            raise ValueError("Disk reserve reached")
        path = artifacts() / "uploads" / (uuid.uuid4().hex + suffix)
        path.parent.mkdir(exist_ok=True)
        file.save(path)
        return submit(
            lambda progress: {
                "performance_id": registry.register(path),
                "status": "query_only_not_learning",
            }
        )

    @app.post("/api/prepare")
    def prepare():
        body = request.get_json()
        pid = body["pid"]
        space = body.get("space", "melodic")
        if space not in (
            "melodic",
            "D64",
            "D128",
            "D256",
            "D512",
            "D1024",
            "culturemert",
            "muq",
        ):
            raise ValueError("Unknown encoder choice")
        registry.row(pid)

        def prepare_selected(progress):
            result = registry.prepare(pid, progress)
            if space in ("culturemert", "muq"):
                result["encoder_features"] = tools.geo.prepare_encoder(
                    pid, space, progress
                )
            return result

        return submit(prepare_selected)

    @app.post("/api/investigate")
    def investigate():
        body = request.get_json()
        pid = body["pid"]
        registry.row(pid)
        question = body.get("question", "").strip()
        full_coverage = body.get("full_coverage", False)
        if type(full_coverage) is not bool:
            raise ValueError("full_coverage must be a boolean")
        space = body.get("space", "melodic")
        if not question or len(question) > 8000:
            raise ValueError("Supply a question under8000 characters")
        if space not in (
            "melodic",
            "D64",
            "D128",
            "D256",
            "D512",
            "D1024",
            "culturemert",
            "muq",
        ):
            raise ValueError("Unknown encoder choice")
        from meikural.orchestrator import Orchestrator

        return submit(
            lambda progress: Orchestrator(tools, model).run(
                pid,
                question,
                space,
                progress,
                allow_user_input=False,
                full_coverage=full_coverage,
                initial_knowledge=True,
            )
        )

    @app.post("/api/tool")
    def tool():
        body = request.get_json()
        name = body.get("name")
        arguments = body.get("arguments", {})
        if name not in tools.catalogue or name in (
            "dispatch",
            "finalise",
            "add_hypothesis",
            "update_hypothesis",
            "compare_hypotheses",
            "get_investigation_state",
        ):
            raise ValueError("Tool unavailable outside investigation")
        tools.query_pid = body.get("query_pid", arguments.get("pid"))
        return submit(lambda progress: tools.call(name, arguments))

    @app.post("/api/unload")
    def unload():
        if any(j["state"] in ("queued", "running") for j in jobs.values()):
            return jsonify(error="Wait for the current job"), 409
        model.unload()
        return jsonify(status="released_vlm_gpu_memory")

    @app.get("/api/jobs/<jid>")
    def job(jid):
        if jid not in jobs:
            abort(404)
        return jsonify(jobs[jid])

    @app.get("/artifact/<aid>")
    def artifact(aid):
        info = tools.artifact_info(aid)
        mime = {
            "image": "image/png",
            "audio": "audio/wav",
            "array": "application/octet-stream",
        }[info["kind"]]
        return send_file(info["path"], mimetype=mime, conditional=True)

    @app.get("/audio/<pid>")
    def audio(pid):
        return send_file(registry.row(pid)["source_path"], conditional=True)

    @app.get("/source/<sid>")
    def source(sid):
        info = tools.books.source(sid)
        path = tools.books.folder / info["path"]
        return send_file(
            path,
            mimetype="application/pdf" if path.suffix == ".pdf" else "text/plain",
            conditional=True,
        )

    @app.get("/api/investigations/<iid>")
    def exported(iid):
        from meikural.common import safe_id

        safe_id(iid)
        path = artifacts() / "investigations" / iid / "ledger.json"
        return send_file(
            path,
            mimetype="application/json",
            as_attachment=True,
            download_name=iid + ".json",
        )

    return app
