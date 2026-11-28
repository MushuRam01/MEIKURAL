"""Loopback-only presentation workspace with one explicit background job at a time."""

import io
import json
import secrets
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from meikural_v2.common import ROOT, output
from meikural_v2.engine import Engine
from meikural_v2.learning import Ledger
from werkzeug.exceptions import HTTPException


def create_app(cfg, engine=None, ledger=None):
    app = Flask(__name__, static_folder=str(Path(__file__).with_name("static")))
    app.config["MAX_CONTENT_LENGTH"] = cfg["feedback"]["maximum_upload_mib"] * 2**20
    engine = engine or Engine(cfg)
    ledger = ledger or Ledger(cfg, engine)
    if ledger.active_path() != engine.base:
        engine = Engine(cfg, ledger.active_path())
        ledger.engine = engine
    token = secrets.token_urlsafe(32)
    worker = ThreadPoolExecutor(max_workers=1)
    guard = threading.Lock()
    jobs = {}
    holder = {"engine": engine, "busy": False}
    app.extensions["meikural_v2"] = {"token": token, "worker": worker, "ledger": ledger}

    def submit(function):
        with guard:
            if holder["busy"]:
                abort(409, description="Another analysis or learning job is running")
            holder["busy"] = True
        identifier = uuid.uuid4().hex
        jobs[identifier] = {"state": "running", "progress": "Starting"}

        def run():
            try:
                result = function(
                    lambda message: jobs[identifier].update(progress=message)
                )
                jobs[identifier].update(state="complete", result=result)
            except (ValueError, TypeError, PermissionError, FileNotFoundError) as error:
                jobs[identifier].update(state="refused", error=str(error))
            except Exception as error:
                app.logger.exception("Analysis/update failed")
                jobs[identifier].update(state="failed", error=str(error))
            finally:
                holder["busy"] = False

        worker.submit(run)
        return jsonify(job_id=identifier), 202

    @app.before_request
    def boundary():
        if request.host.split(":")[0] not in ["127.0.0.1", "localhost"]:
            abort(403)
        if request.method == "POST" and not secrets.compare_digest(
            request.headers.get("X-Meikural-Token", ""), token
        ):
            abort(403)

    @app.errorhandler(Exception)
    def error(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        if isinstance(
            error, (ValueError, TypeError, PermissionError, FileNotFoundError)
        ):
            return jsonify(error=str(error)), 400
        app.logger.exception("Request failed")
        return jsonify(error=str(error)), 500

    def analysis(identifier):
        if len(identifier) != 24 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            abort(404)
        path = output(cfg) / "analyses" / (identifier + ".json")
        if not path.exists():
            abort(404)
        return json.loads(path.read_text())

    @app.get("/")
    def home():
        return (
            (Path(app.static_folder) / "index.html")
            .read_text()
            .replace("__TOKEN__", token)
        )

    @app.get("/api/state")
    def state():
        engine = holder["engine"]
        folder = output(cfg) / "analyses"
        analyses = []
        saved_results = []
        for path in sorted(
            folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )[:100]:
            r = json.loads(path.read_text())
            saved_results.append(r)
            analyses.append(
                {
                    "id": r["id"],
                    "audio": Path(r["audio_path"]).name,
                    "top": r["ranking"][0]["raag"] if r["ranking"] else "No prediction",
                    "protected": r["protected_for_learning"],
                }
            )
        report = output(cfg) / "evaluation/report.json"
        from meikural_v2.acquisition import suggestions

        return jsonify(
            suggestions=suggestions(saved_results),
            version=cfg["version"],
            kind=engine.model.meta["kind"],
            labels=engine.model.names,
            busy=holder["busy"],
            learning=ledger.state(),
            analyses=analyses,
            development=engine.release["metrics"],
            evaluation=json.loads(report.read_text()) if report.exists() else None,
        )

    @app.post("/api/upload")
    def upload():
        file = request.files.get("audio")
        if not file or Path(file.filename).suffix.lower() not in [
            ".mp3",
            ".wav",
            ".flac",
            ".m4a",
            ".mp4",
            ".ogg",
            ".opus",
            ".aac",
        ]:
            raise ValueError("Choose a supported audio file")
        if shutil.disk_usage(ROOT).free < cfg["feedback"]["minimum_free_gib"] * 2**30:
            raise ValueError("Insufficient disk reserve")
        folder = output(cfg) / "uploads"
        folder.mkdir(exist_ok=True)
        path = folder / (uuid.uuid4().hex + Path(file.filename).suffix.lower())
        file.save(path)
        return jsonify(path=str(path), name=file.filename)

    @app.post("/api/analyse")
    def analyse():
        body = request.get_json()
        path = Path(str(body.get("path", ""))).expanduser()
        if not path.is_file():
            raise ValueError("Audio file does not exist")
        return submit(lambda progress: holder["engine"].analyse(path, progress))

    @app.get("/api/jobs/<identifier>")
    def job(identifier):
        if identifier not in jobs:
            abort(404)
        return jsonify(jobs[identifier])

    @app.get("/api/analysis/<identifier>")
    def saved(identifier):
        return jsonify(analysis(identifier))

    @app.get("/api/audio/<identifier>")
    def audio(identifier):
        return send_file(analysis(identifier)["audio_path"], conditional=True)

    @app.get("/api/export/<identifier>")
    def export(identifier):
        return jsonify(analysis(identifier))

    @app.get("/api/reference/<identifier>/<int:index>")
    def reference(identifier, index):
        result = analysis(identifier)
        if index not in [r["index"] for r in result["references"]]:
            abort(404)
        engine = holder["engine"]
        if result["model_sha256"] != engine.model.meta["weights_sha256"]:
            raise ValueError(
                "Reference model changed; reopen original release before playback"
            )
        row = engine.references[index]
        import soundfile as sf
        from ragsense.audio.segments import segment

        stream = io.BytesIO()
        sf.write(
            stream,
            segment(
                row["source_path"],
                row["start_s"],
                min(row["end_s"], row["start_s"] + 30),
                22050,
            ),
            22050,
            format="WAV",
        )
        stream.seek(0)
        return send_file(stream, mimetype="audio/wav", conditional=True)

    @app.get("/api/plot/<identifier>")
    def plot(identifier):
        result = analysis(identifier)
        from meikural_v2.visuals import figure

        return send_file(figure(result), mimetype="image/png")

    @app.get("/api/confusion/<kind>")
    def confusion(kind):
        if kind not in ["songs", "chunks"]:
            abort(404)
        path = output(cfg) / "evaluation" / ("confusion_" + kind + ".png")
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="image/png")

    @app.post("/api/learning")
    def learning():
        return jsonify(ledger.enable(request.get_json().get("enabled")))

    @app.post("/api/feedback")
    def feedback():
        body = request.get_json()
        return jsonify(id=ledger.stage(body.get("analysis_id"), body))

    @app.post("/api/consolidate")
    def consolidate():
        body = request.get_json()

        def update(progress):
            result = ledger.consolidate(
                body.get("ids", []),
                body.get("reviewer"),
                body.get("authorised"),
                progress,
            )
            holder["engine"] = Engine(cfg, ledger.active_path())
            ledger.engine = holder["engine"]
            return result

        return submit(update)

    @app.post("/api/withdraw")
    def withdraw():
        if holder["busy"]:
            abort(409)
        body = request.get_json()
        return jsonify(
            ledger.withdraw(
                body.get("ids", []), body.get("reviewer"), body.get("authorised")
            )
        )

    @app.post("/api/rollback")
    def rollback():
        if holder["busy"]:
            abort(409)
        body = request.get_json()
        result = ledger.rollback(
            body.get("release_id"), body.get("reviewer"), body.get("authorised")
        )
        holder["engine"] = Engine(cfg, ledger.active_path())
        ledger.engine = holder["engine"]
        return jsonify(result)

    @app.get("/presentation")
    def presentation():
        return send_file(ROOT / "AI_system_v2/presentation/index.html")

    return app
