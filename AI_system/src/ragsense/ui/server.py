"""Loopback-only local app with one inference/training worker and explicit update actions."""

import io
import json
import secrets
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from ragsense.audio.segments import segment
from ragsense.common import ROOT, file_hash, read_rows
from ragsense.feedback.acquisition import suggest
from ragsense.feedback.store import Store
from ragsense.inference.engine import Engine
from ragsense.inference.report import plot, plot_melody


def create_app(cfg, engine=None, store=None):
    app = Flask(__name__, static_folder="static")
    app.config["MAX_CONTENT_LENGTH"] = cfg["feedback"]["maximum_upload_mib"] * 2**20
    token = secrets.token_urlsafe(32)
    worker = ThreadPoolExecutor(max_workers=1)
    jobs = {}
    guard = threading.Lock()
    initial = engine or Engine(cfg)
    ledger = store or Store(cfg, initial)
    holder = {"engine": initial, "busy": False}
    app.extensions["meikural"] = {
        "store": ledger,
        "token": token,
        "jobs": jobs,
        "worker": worker,
        "holder": holder,
    }

    def current():
        path = ledger.active_path()
        if holder["engine"].base != path:
            replacement = Engine(cfg, model_base=path)
            replacement.encoder = holder["engine"].encoder
            holder["engine"] = replacement
            ledger.engine = replacement
        return holder["engine"]

    def analysis(identifier):
        if len(identifier) != 24 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            abort(404)
        path = ROOT / cfg["output_root"] / "analyses" / (identifier + ".json")
        if not path.is_file():
            abort(404)
        return json.loads(path.read_text()), path

    def submit(function):
        with guard:
            if holder["busy"]:
                abort(409, description="A job is already running")
            holder["busy"] = True
        identifier = uuid.uuid4().hex
        jobs[identifier] = {
            "id": identifier,
            "state": "running",
            "progress": "Starting",
        }

        def run():
            try:
                result = function(
                    lambda message: jobs[identifier].update(progress=message)
                )
                jobs[identifier].update(state="complete", result=result)
            except Exception as error:
                app.logger.exception("Local analysis/update job failed")
                jobs[identifier].update(
                    state="failed", error=f"{type(error).__name__}: {error}"
                )
            finally:
                holder["busy"] = False

        worker.submit(run)
        return jsonify({"job_id": identifier}), 202

    @app.before_request
    def local_request():
        if request.host.split(":")[0] not in {"localhost", "127.0.0.1"}:
            abort(403)
        if request.method in {"POST", "PUT", "DELETE"} and not secrets.compare_digest(
            request.headers.get("X-Meikural-Token", ""), token
        ):
            abort(403, description="Local request token required")

    @app.errorhandler(Exception)
    def error_response(error):
        code = getattr(error, "code", 400)
        return jsonify({"error": str(error)}), code

    @app.get("/")
    def home():
        html = (
            (Path(__file__).parent / "static/index.html")
            .read_text()
            .replace("__TOKEN__", token)
        )
        return html, 200, {"Cache-Control": "no-store"}

    @app.get("/api/state")
    def state():
        engine = current()
        root = ROOT / cfg["output_root"]
        files = []
        for path in sorted(
            (root / "analyses").glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:30]:
            result = json.loads(path.read_text())
            files.append(
                {
                    "id": result["id"],
                    "audio": Path(result["audio_path"]).name,
                    "decision": result["decision"]["state"],
                    "model_version": result["model_version"],
                }
            )
        annotations = root / "annotations/manifest.json"
        phrase = root / "phrase_library/manifest.json"
        return jsonify(
            {
                "version": engine.head.manifest["configuration"]["version"],
                "labels": engine.head.names,
                "selection": engine.head.manifest["selection_metrics"],
                "calibration": engine.calibration,
                "feedback": ledger.state(),
                "analyses": files,
                "busy": holder["busy"],
                "annotation_import": json.loads(annotations.read_text())
                if annotations.exists()
                else None,
                "phrase_pilot": {
                    k: v
                    for k, v in json.loads(phrase.read_text()).items()
                    if k != "references"
                }
                if phrase.exists()
                else None,
                "warning": "Research prototype: weak measured accuracy; no validated universal unknown or film-song recognition",
            }
        )

    @app.post("/api/analyse")
    def analyse_audio():
        body = request.get_json()
        path = Path(str(body.get("path", ""))).expanduser()
        if not path.is_file():
            raise ValueError("Audio path does not exist")
        return submit(
            lambda progress: current().analyse(
                path, melody=body.get("melody") is True, progress=progress
            )
        )

    @app.post("/api/upload")
    def upload():
        import shutil

        if shutil.disk_usage(ROOT).free < cfg["feedback"]["minimum_free_gib"] * 2**30:
            raise RuntimeError("Upload would violate disk reserve")
        f = request.files.get("audio")
        if not f or Path(f.filename).suffix.lower() not in {
            ".mp3",
            ".wav",
            ".flac",
            ".m4a",
            ".mp4",
            ".ogg",
            ".opus",
            ".aac",
        }:
            raise ValueError("Choose an audio file")
        folder = ROOT / cfg["output_root"] / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (uuid.uuid4().hex + Path(f.filename).suffix.lower())
        f.save(path)
        return jsonify(
            {
                "path": str(path),
                "original_name": f.filename,
                "checksum": file_hash(path),
            }
        )

    @app.get("/api/jobs/<identifier>")
    def job(identifier):
        if identifier not in jobs:
            abort(404)
        return jsonify(jobs[identifier])

    @app.get("/api/analysis/<identifier>")
    def get_analysis(identifier):
        return jsonify(analysis(identifier)[0])

    @app.get("/api/export/<identifier>")
    def export(identifier):
        return send_file(analysis(identifier)[1], as_attachment=True)

    @app.get("/api/plot/<identifier>")
    def image(identifier):
        result, path = analysis(identifier)
        image_path = path.with_suffix(".png")
        if not image_path.exists():
            plot(result, image_path)
        return send_file(image_path, mimetype="image/png")

    @app.get("/api/melody-plot/<identifier>")
    def musical_image(identifier):
        result, path = analysis(identifier)
        if not result.get("melody"):
            abort(404)
        target = path.with_name(identifier + ".melody.png")
        if not target.exists():
            plot_melody(result, target)
        return send_file(target, mimetype="image/png")

    @app.get("/api/audio/<identifier>")
    def audio(identifier):
        result, _ = analysis(identifier)
        if file_hash(result["audio_path"]) != result["input_identity"]["file_checksum"]:
            raise ValueError("Input audio changed after analysis")
        return send_file(result["audio_path"], conditional=True)

    @app.get("/api/reference/<identifier>/<int:number>")
    def reference(identifier, number):
        import soundfile as sf

        result, _ = analysis(identifier)
        references = unique_references(result)
        if number >= len(references):
            abort(404)
        row = references[number]
        if file_hash(row["audio_path"]) != row["file_checksum"]:
            raise ValueError("Reference audio changed after indexing")
        audio = segment(
            row["audio_path"],
            row["start_s"],
            min(row["end_s"], row["start_s"] + 30),
            22050,
        )
        data = io.BytesIO()
        sf.write(data, audio, 22050, format="WAV", subtype="PCM_16")
        data.seek(0)
        return send_file(data, mimetype="audio/wav")

    @app.post("/api/learning")
    def learning():
        return jsonify(ledger.set_learning(request.get_json().get("enabled")))

    @app.post("/api/feedback")
    def feedback():
        body = request.get_json()
        return jsonify({"id": ledger.stage(str(body["analysis_id"]), body)})

    @app.post("/api/consolidate")
    def consolidate():
        body = request.get_json()
        return submit(
            lambda progress: ledger.consolidate(
                body["ids"], body.get("reviewer", ""), body.get("authorised") is True
            )
        )

    @app.post("/api/rollback")
    def rollback():
        if holder["busy"]:
            raise ValueError("Wait for the active job before rollback")
        body = request.get_json()
        return jsonify(
            ledger.rollback(
                body["release_id"],
                body.get("reviewer", ""),
                body.get("authorised") is True,
            )
        )

    @app.post("/api/withdraw")
    def withdraw():
        if holder["busy"]:
            raise ValueError("Wait for the active job before withdrawal")
        body = request.get_json()
        return jsonify(
            ledger.withdraw(
                body["ids"], body.get("reviewer", ""), body.get("authorised") is True
            )
        )

    @app.get("/api/acquisition")
    def acquisition():
        return jsonify(suggest(cfg) if ledger.state()["learning_enabled"] else [])

    @app.get("/api/annotation-review")
    def annotation_review():
        path = ROOT / cfg["output_root"] / "annotations/review.jsonl"
        return jsonify(read_rows(path)[:100] if path.exists() else [])

    return app


def unique_references(result):
    seen = set()
    rows = []
    for window in result["windows"]:
        for row in window.get("references", []):
            key = (row["file_checksum"], row["start_s"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
    return rows


def serve(cfg):
    if cfg["ui"]["host"] not in {"127.0.0.1", "localhost"}:
        raise ValueError("This research app only serves on loopback")
    app = create_app(cfg)
    app.run(
        host=cfg["ui"]["host"],
        port=cfg["ui"]["port"],
        debug=False,
        use_reloader=False,
        threaded=True,
    )
