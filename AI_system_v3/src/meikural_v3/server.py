"""Local Studio with bounded jobs, opaque upload IDs and explicit learning actions."""

import io
import json
import secrets
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from meikural_v3.common import file_hash, output, save_json
from meikural_v3.engine import Engine
from meikural_v3.learning import Ledger, active_path
from meikural_v3.reasoning import explain


def create_app(cfg, engine=None):
    app = Flask(__name__, static_folder=str(Path(__file__).with_name("static")))
    app.config["MAX_CONTENT_LENGTH"] = cfg["deployment"]["max_upload_mib"] * 2**20
    engine = engine or Engine(cfg, active_path(cfg))
    ledger = Ledger(cfg, engine)
    token = secrets.token_urlsafe(32)
    pool = ThreadPoolExecutor(max_workers=1)
    guard = threading.Lock()
    holder = {"engine": engine, "busy": False}
    root = output(cfg)
    cancellations = {}
    for path in (root / "jobs").glob("*.json"):
        old = json.loads(path.read_text())
        if old["state"] in ("queued", "running"):
            save_json(
                path,
                {
                    "state": "failed",
                    "error": "Previous service interrupted; resubmit to reuse verified caches",
                },
            )
    app.extensions["v3"] = {"token": token, "pool": pool, "ledger": ledger}

    @app.before_request
    def boundary():
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.method == "POST" and not secrets.compare_digest(
            request.headers.get("X-Meikural-Token", ""), token
        ):
            abort(403)

    @app.errorhandler(Exception)
    def error(exception):
        if isinstance(exception, HTTPException):
            return jsonify(error=exception.description), exception.code
        if isinstance(
            exception, (ValueError, TypeError, KeyError, OSError, PermissionError)
        ):
            return jsonify(error=str(exception)), 400
        app.logger.exception("V3 request failed")
        return jsonify(error="Analysis failed; inspect local diagnostics"), 500

    def submit(function, cancellable=True):
        with guard:
            if holder["busy"]:
                abort(409, description="Another job is running")
            holder["busy"] = True
        identifier = uuid.uuid4().hex
        cancelled = threading.Event()
        cancellations[identifier] = (cancelled, cancellable)
        destination = root / "jobs" / (identifier + ".json")
        save_json(destination, {"state": "queued"})

        def work():
            def progress(text):
                if cancelled.is_set():
                    raise InterruptedError("Analysis cancelled")
                save_json(destination, {"state": "running", "progress": text})

            try:
                save_json(destination, {"state": "running"})
                result = function(progress)
                if cancelled.is_set():
                    raise InterruptedError("Analysis cancelled")
                save_json(destination, {"state": "complete", "result": result})
            except InterruptedError:
                save_json(destination, {"state": "cancelled"})
            except Exception as exc:
                app.logger.exception("V3 job failed")
                save_json(destination, {"state": "failed", "error": str(exc)})
            finally:
                with guard:
                    holder["busy"] = False

        pool.submit(work)
        return jsonify(job_id=identifier), 202

    @app.get("/")
    def home():
        return (
            (Path(app.static_folder) / "index.html")
            .read_text()
            .replace("__TOKEN__", token)
        )

    @app.get("/api/state")
    def state():
        results = []
        for path in sorted(
            (root / "analyses").glob("*/*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            if path.name.endswith(".private.json"):
                continue
            value = json.loads(path.read_text())
            results.append(
                {
                    "analysis_id": value["analysis_id"],
                    "protected": value["protected"],
                    "summary": value["explanation"]["summary"],
                }
            )
            if len(results) == 50:
                break
        return jsonify(
            **holder["engine"].state(),
            busy=holder["busy"],
            learning=ledger.state(),
            analyses=results,
        )

    @app.post("/api/analyses")
    def analyse():
        upload = request.files.get("audio")
        if not upload or Path(upload.filename).suffix.lower() not in (
            ".wav",
            ".mp3",
            ".flac",
            ".m4a",
            ".ogg",
            ".opus",
            ".aac",
        ):
            raise ValueError("Choose a supported audio file")
        incoming = request.content_length or cfg["deployment"]["max_upload_mib"] * 2**20
        if (
            shutil.disk_usage(root).free - incoming
            < cfg["deployment"]["minimum_free_gib"] * 2**30
        ):
            raise ValueError("Disk reserve reached")
        folder = root / "uploads"
        folder.mkdir(exist_ok=True)
        path = folder / (uuid.uuid4().hex + Path(upload.filename).suffix.lower())
        upload.save(path)
        return submit(lambda progress: holder["engine"].analyse(path, progress))

    @app.get("/api/jobs/<identifier>")
    def job(identifier):
        if len(identifier) != 32 or any(
            c not in "0123456789abcdef" for c in identifier
        ):
            abort(404)
        path = root / "jobs" / (identifier + ".json")
        if not path.exists():
            abort(404)
        return jsonify(json.loads(path.read_text()))

    @app.get("/api/analyses/<identifier>")
    def saved(identifier):
        return jsonify(holder["engine"].saved(identifier))

    @app.post("/api/jobs/<identifier>/cancel")
    def cancel(identifier):
        if identifier not in cancellations:
            abort(404)
        event, cancellable = cancellations[identifier]
        if not cancellable:
            abort(
                409,
                description="Candidate training is checkpointed; cancellation is not available through this endpoint",
            )
        event.set()
        return jsonify(status="cancellation_requested")

    @app.get("/api/audio/<identifier>")
    def audio(identifier):
        return send_file(
            holder["engine"].saved(identifier, private=True)["path"], conditional=True
        )

    @app.get("/api/analyses/<identifier>/contour")
    def contour(identifier):
        engine = holder["engine"]
        private = engine.saved(identifier, private=True)
        receipt = json.loads(Path(private["receipt"]).read_text())
        data = engine.features._load(
            receipt["contour_source"], receipt["contour_sha256"]
        )
        step = max(1, (len(data["time_s"]) + 1999) // 2000)
        return jsonify(
            time_s=data["time_s"][::step].tolist(),
            pitch_hz=data["pitch_hz"][::step].tolist(),
            tonic_candidates=receipt["tonic_candidates"],
            status="automatic_experimental_not_reviewed_gold",
        )

    @app.post("/api/analyses/<identifier>/questions")
    def question(identifier):
        body = request.get_json()
        return submit(
            lambda progress: explain(
                holder["engine"],
                holder["engine"].saved(identifier),
                body.get("question"),
                body.get("use_llm") is True,
            )
        )

    @app.post("/api/analyses/<identifier>/inspect")
    def inspect(identifier):
        from meikural_v3.reasoning import Tools

        args = request.get_json()
        args["analysis_id"] = identifier
        return jsonify(
            Tools(holder["engine"], holder["engine"].saved(identifier)).call(
                {"call_id": "interface", "tool": "inspect_geometry", "arguments": args}
            )
        )

    @app.get("/api/analyses/<identifier>/plot")
    def plot(identifier):
        from meikural_v3.geometry import Geometry

        args = {
            "view": request.args.get("view", "pca"),
            "start_s": float(request.args.get("start_s", 0)),
            "end_s": float(request.args["end_s"]),
            "dimensions": [
                int(request.args.get("x", 0)),
                int(request.args.get("y", 1)),
            ],
            "limit": 3,
        }
        return send_file(
            Geometry(holder["engine"], holder["engine"].saved(identifier)).image(args),
            mimetype="image/png",
        )

    @app.get("/api/analyses/<identifier>/references/<asset_id>")
    def reference(identifier, asset_id):
        engine = holder["engine"]
        result = engine.saved(identifier)
        allowed = {r["source_id"] for r in result["evidence"] if r["units"] == "cosine"}
        if engine.cfg.get("geometry_enabled"):
            from meikural_v3.geometry import load_geometry

            try:
                meta, _ = load_geometry(engine.cfg, result["release_id"], engine.base)
                allowed.update(r["asset_id"] for r in meta["rows"])
            except FileNotFoundError:
                pass
        if asset_id not in allowed:
            abort(404)
        row = engine.registry.by_id.get(asset_id)
        if not row or row["role"] != "fit":
            abort(404)
        if file_hash(row["source_path"]) != row["file_checksum"]:
            raise ValueError("Reference source changed")
        receipt = json.loads(
            engine.features.receipt_path(row["file_checksum"]).read_text()
        )
        import soundfile as sf
        from ragsense.audio.segments import segment

        stream = io.BytesIO()
        start = float(request.args.get("start_s", 0))
        end = min(float(request.args.get("end_s", start + 20)), receipt["duration_s"])
        if not 0 <= start < end <= min(start + 30, receipt["duration_s"]):
            raise ValueError(
                "Reference playback needs a valid interval of at most 30 seconds"
            )
        sf.write(
            stream,
            segment(row["source_path"], start, end, 22050),
            22050,
            format="WAV",
        )
        stream.seek(0)
        return send_file(stream, mimetype="audio/wav", conditional=True)

    @app.post("/api/learning")
    def learning():
        return jsonify(ledger.enable(request.get_json().get("enabled")))

    @app.post("/api/reviews")
    def review():
        return jsonify(feedback_id=ledger.stage(request.get_json()))

    @app.post("/api/consolidations")
    def consolidate():
        body = request.get_json()

        def update(progress):
            result = ledger.consolidate(
                body.get("ids"), body.get("reviewer"), body.get("authorised")
            )
            holder["engine"] = Engine(cfg, active_path(cfg))
            ledger.engine = holder["engine"]
            return result

        return submit(update, cancellable=False)

    @app.post("/api/discovery/observations")
    def observe():
        return jsonify(ledger.observe(request.get_json()["analysis_id"]))

    @app.get("/api/discovery/groups")
    def discovery():
        from meikural_v3.world import discover

        return jsonify(discover(cfg, ledger))

    @app.post("/api/rollback")
    def rollback():
        if holder["busy"]:
            abort(409)
        body = request.get_json()
        result = ledger.rollback(
            body.get("release_id"), body.get("reviewer"), body.get("authorised")
        )
        holder["engine"] = Engine(cfg, active_path(cfg))
        ledger.engine = holder["engine"]
        return jsonify(result)

    @app.post("/api/withdraw")
    def withdraw():
        body = request.get_json()
        return jsonify(
            ledger.withdraw(
                body.get("feedback_id"), body.get("reviewer"), body.get("authorised")
            )
        )

    return app
