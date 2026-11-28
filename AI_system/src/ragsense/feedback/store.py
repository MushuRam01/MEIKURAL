"""Transactional feedback staging and authorised, regression-gated model releases."""

import copy
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np
from ragsense.common import ROOT, digest, file_hash, read_rows, save_json, write_rows
from ragsense.feedback.screen import screen
from ragsense.models.calibration import fit as recalibrate
from ragsense.models.data import load_development
from ragsense.models.head import Head
from ragsense.models.ridge import train as fit_ridge
from ragsense.models.train import metrics
from ragsense.runtime import output


class Store:
    def __init__(self, cfg, engine):
        self.cfg = cfg
        self.engine = engine
        self.root = ROOT / cfg["output_root"] / "feedback" / engine.experiment
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "feedback.sqlite3"
        with self.connect() as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL); CREATE TABLE IF NOT EXISTS feedback(id TEXT PRIMARY KEY,analysis_id TEXT NOT NULL,kind TEXT NOT NULL,payload TEXT NOT NULL,status TEXT NOT NULL,created REAL NOT NULL); CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,kind TEXT,payload TEXT,created REAL); CREATE TABLE IF NOT EXISTS releases(id TEXT PRIMARY KEY,parent TEXT,model_path TEXT NOT NULL,status TEXT NOT NULL,manifest TEXT NOT NULL,created REAL NOT NULL);"
            )
            base = "base-" + file_hash(engine.base / "model.json")[:16]
            db.execute(
                "INSERT OR IGNORE INTO releases VALUES(?,?,?,?,?,?)",
                (
                    base,
                    None,
                    str(engine.base),
                    "published",
                    json.dumps(
                        {
                            "model_sha256": file_hash(engine.base / "model.json"),
                            "base": True,
                        }
                    ),
                    time.time(),
                ),
            )
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES(?,?)", ("active_release", base)
            )
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES(?,?)",
                ("learning_enabled", json.dumps(cfg["feedback"]["enabled"])),
            )

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def state(self):
        with self.connect() as db:
            settings = {
                r["key"]: r["value"] for r in db.execute("SELECT * FROM settings")
            }
            feedback = [
                dict(r)
                for r in db.execute("SELECT * FROM feedback ORDER BY created DESC")
            ]
            releases = [
                dict(r)
                for r in db.execute("SELECT * FROM releases ORDER BY created DESC")
            ]
        for row in feedback:
            row["payload"] = json.loads(row["payload"])
        for row in releases:
            row["manifest"] = json.loads(row["manifest"])
        return {
            "learning_enabled": json.loads(settings["learning_enabled"]),
            "active_release": settings["active_release"],
            "feedback": feedback,
            "releases": releases,
        }

    def set_learning(self, enabled):
        if not isinstance(enabled, bool):
            raise TypeError("Learning toggle must be boolean")
        with self.connect() as db:
            db.execute(
                "UPDATE settings SET value=? WHERE key=?",
                (json.dumps(enabled), "learning_enabled"),
            )
        return self.state()

    def active_path(self):
        state = self.state()
        release = next(
            r for r in state["releases"] if r["id"] == state["active_release"]
        )
        return self.verified_path(release)

    def verified_path(self, release):
        manifest = release["manifest"]
        if isinstance(manifest, str):
            manifest = json.loads(manifest)
        path = Path(release["model_path"])
        for filename, key in [
            ("model.json", "model_sha256"),
            ("calibration.json", "calibration_sha256"),
            ("episodes.jsonl", "episodes_sha256"),
        ]:
            if key in manifest and file_hash(path / filename) != manifest[key]:
                raise ValueError("Published release payload changed")
        return path

    def stage(self, analysis_id, payload):
        if not self.state()["learning_enabled"]:
            raise ValueError("Enable the learning review pool before staging feedback")
        if len(analysis_id) != 24 or any(
            c not in "0123456789abcdef" for c in analysis_id
        ):
            raise ValueError("Invalid analysis ID")
        path = ROOT / self.cfg["output_root"] / "analyses" / (analysis_id + ".json")
        if not path.exists():
            raise ValueError("Unknown analysis")
        analysis = json.loads(path.read_text())
        kind = payload.get("kind")
        reviewer = str(payload.get("reviewer", "")).strip()
        if kind not in {"raag", "sa", "feature", "unsure"} or not reviewer:
            raise ValueError("Choose a feedback kind and name the reviewer")
        payload = dict(
            payload,
            reviewer=reviewer,
            analysis_sha256=file_hash(path),
            file_checksum=analysis["input_identity"]["file_checksum"],
            source_path=analysis["audio_path"],
        )
        if kind == "raag":
            existing = payload.get("label_id") in self.engine.head.names
            novel = bool(str(payload.get("new_label", "")).strip())
            if existing == novel:
                raise ValueError(
                    "Choose exactly one existing concept or explicit provisional name"
                )
            a = float(payload.get("start_s", 0))
            b = float(payload.get("end_s", analysis["duration_s"]))
            if (
                not np.isfinite(a + b)
                or not 0 <= a < b <= analysis["duration_s"] + 0.001
            ):
                raise ValueError("Feedback interval outside real audio")
            payload.update(start_s=a, end_s=b)
        if kind == "sa":
            frequency = float(payload.get("frequency_hz", 0))
            if not np.isfinite(frequency) or not 30 <= frequency <= 1000:
                raise ValueError("Invalid human tonic frequency")
            payload["frequency_hz"] = frequency
        identifier = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO feedback VALUES(?,?,?,?,?,?)",
                (
                    identifier,
                    analysis_id,
                    kind,
                    json.dumps(payload, allow_nan=False),
                    "staged",
                    time.time(),
                ),
            )
        return identifier

    def consolidate(self, identifiers, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError(
                "Explicit consolidation authorisation and reviewer required"
            )
        if not self.state()["learning_enabled"]:
            raise PermissionError("Learning disabled")
        if self.engine.experiment != "combined":
            raise ValueError(
                "Primary benchmark is read-only; new learning requires reviewed artist grouping. Use the combined research profile."
            )
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ValueError("Select unique staged feedback IDs")
        available = {r["id"]: r for r in self.state()["feedback"]}
        selected = [
            available[i]
            for i in identifiers
            if i in available and available[i]["status"] == "staged"
        ]
        if len(selected) != len(identifiers):
            raise ValueError("Unknown or already processed feedback")
        if any(r["kind"] != "raag" for r in selected):
            raise ValueError(
                "Model consolidation accepts raag-label feedback only; Sa/feature/unsure notes remain review records"
            )
        prior = self.state()["active_release"]
        active = self.active_path()
        old = Head(active)
        cfg = copy.deepcopy(self.cfg)
        baseX, baserows, meta = load_development(
            dict(cfg, output_root=str(active.parent)), active.name
        )
        additions = []
        newrows = []
        names = dict(old.names)
        episodes = []
        old_episodes = active / "episodes.jsonl"
        if old_episodes.exists():
            episodes = read_rows(old_episodes)
        for feedback in selected:
            payload = feedback["payload"]
            analysis_path = (
                ROOT
                / self.cfg["output_root"]
                / "analyses"
                / (feedback["analysis_id"] + ".json")
            )
            if file_hash(analysis_path) != payload["analysis_sha256"]:
                raise ValueError("Reviewed analysis changed")
            analysis = json.loads(analysis_path.read_text())
            if analysis.get(
                "runtime_feature_protocol",
                self.engine.head.manifest.get("feature_protocol"),
            ) != self.engine.head.manifest.get("feature_protocol"):
                raise ValueError(
                    "Learning features use a different device/model protocol; create a deliberately versioned compatible extraction"
                )
            path = Path(payload["source_path"])
            if file_hash(path) != payload["file_checksum"]:
                raise ValueError("Reviewed source changed")
            admission = screen(path, self.engine, self.root / "screens")
            if admission["status"] != "screened_learning_candidate":
                raise ValueError("Learning admission refused: " + admission["reason"])
            if feedback["kind"] != "raag":
                continue
            label = payload.get("label_id")
            if label not in names:
                name = str(payload["new_label"]).strip()
                normal = "".join(ch for ch in name.casefold() if ch.isalnum())
                reserved = {
                    "".join(
                        ch
                        for ch in r["final_label"]["name_canonical"].casefold()
                        if ch.isalnum()
                    )
                    for r in self.engine.catalog.records.values()
                    if r["final_label"]
                    and r["final_label"]["concept_id"] not in old.labels
                }
                if normal in reserved:
                    raise ValueError(
                        "Withheld concept identity cannot be introduced by ordinary feedback"
                    )
                if normal in {
                    "".join(ch for ch in n.casefold() if ch.isalnum())
                    for n in names.values()
                }:
                    raise ValueError(
                        "Use the existing concept ID; aliases are not automatically merged"
                    )
                label = "user-provisional:" + digest(normal)[:20]
                names[label] = name
            features = analysis_path.with_suffix(".features.npz")
            if not features.exists():
                raise ValueError("No usable features for feedback")
            if (
                not analysis.get("learning_features_sha256")
                or file_hash(features) != analysis["learning_features_sha256"]
            ):
                raise ValueError(
                    "Reviewed feature integrity missing/changed; reanalyse and stage a fresh review"
                )
            with np.load(features, allow_pickle=False) as data:
                keep = (data["start_s"] >= payload["start_s"] - 0.001) & (
                    data["end_s"] <= payload["end_s"] + 0.001
                )
                if not keep.any():
                    raise ValueError(
                        "Interval contains no complete encoder window; choose a longer interval"
                    )
                for vector, a, b in zip(
                    data["summary"][keep],
                    data["start_s"][keep],
                    data["end_s"][keep],
                    strict=True,
                ):
                    additions.append(vector)
                    newrows.append(
                        {
                            "inventory_id": "feedback-" + feedback["id"],
                            "evidence_group": admission["evidence_group"],
                            "label_id": label,
                            "role": "train",
                            "start_s": float(a),
                            "end_s": float(b),
                            "valid_duration_s": float(b - a),
                            "chronological_index": len(newrows),
                            "file_checksum": payload["file_checksum"],
                        }
                    )
                averaged = data["summary"][keep].mean(0)
                averaged /= np.linalg.norm(averaged)
            episodes.append(
                {
                    "feedback_id": feedback["id"],
                    "file_checksum": payload["file_checksum"],
                    "evidence_group": admission["evidence_group"],
                    "label_id": label,
                    "label_name": names[label],
                    "audio_path": str(path),
                    "start_s": payload["start_s"],
                    "end_s": payload["end_s"],
                    "summary": averaged.tolist(),
                    "source": "explicitly reviewed feedback; provisional musical label",
                    "reviewer": payload["reviewer"],
                    "data_role": "approved_learning_snapshot",
                    "audio_fingerprint": admission.get("audio_fingerprint"),
                }
            )
        if not additions:
            raise ValueError(
                "This selection records reviews only; select raag feedback to create a trained release"
            )
        # A parent cannot acquire conflicting labels or leak from protected roles through a new encode.
        group_labels = {}
        for row in baserows + newrows:
            if row["role"] == "train":
                if (
                    row["evidence_group"] in group_labels
                    and group_labels[row["evidence_group"]] != row["label_id"]
                ):
                    raise ValueError(
                        "Contradictory parent labels require registry review, not silent overwrite"
                    )
                group_labels[row["evidence_group"]] = row["label_id"]
        if (
            shutil.disk_usage(self.root).free
            < self.cfg["feedback"]["minimum_free_gib"] * 2**30
        ):
            raise RuntimeError("Learning release would violate disk reserve")
        identifier = "release-" + uuid.uuid4().hex[:16]
        release_root = self.root / "releases" / identifier
        cfg["version"] = identifier
        cfg["output_root"] = str(release_root)
        cfg["training"]["ridge_penalties"] = [
            old.manifest["selected_control"]["ridge_penalty"]
        ]
        cfg["training"]["ridge_views"] = [old.manifest["selected_control"]["view"]]
        target = output(cfg, self.engine.experiment)
        target.mkdir(parents=True)
        X = np.concatenate([baseX, np.stack(additions)])
        rows = baserows + newrows
        meta = dict(
            meta,
            rows=rows,
            labels=sorted(names),
            names=names,
            identity=digest([meta["identity"], identifiers, prior]),
        )
        np.savez_compressed(target / "development.npz", X=X)
        meta["npz_sha256"] = file_hash(target / "development.npz")
        save_json(target / "development.json", meta)
        fit_ridge(cfg, self.engine.experiment, dataset=(X, rows, meta))
        new = Head(target)
        before = metrics(old.scores(baseX), baserows, "selection", old.labels)
        after = metrics(new.scores(baseX), baserows, "selection", new.labels)
        passed = (
            after["accuracy"]
            >= before["accuracy"] - self.cfg["feedback"]["maximum_regression_drop"]
            and after["macro_f1"]
            >= before["macro_f1"] - self.cfg["feedback"]["maximum_regression_drop"]
        )
        report = {
            "id": identifier,
            "parent": prior,
            "feedback_ids": identifiers,
            "reviewer": reviewer,
            "regression_before": before,
            "regression_after": after,
            "regression_passed": passed,
            "regression_scope": "Repeated development selection bank, not pristine final testing",
            "model_sha256": file_hash(target / "model.json"),
            "status": "published" if passed else "rejected_regression",
        }
        if passed:
            recalibrate(cfg, self.engine.experiment)
            write_rows(target / "episodes.jsonl", episodes)
            report["calibration_sha256"] = file_hash(target / "calibration.json")
            report["episodes_sha256"] = file_hash(target / "episodes.jsonl")
        save_json(target / "release.json", report)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT value FROM settings WHERE key='active_release'"
            ).fetchone()[0]
            if current != prior:
                raise RuntimeError(
                    "Active release changed during consolidation; candidate not published"
                )
            if not json.loads(
                db.execute(
                    "SELECT value FROM settings WHERE key='learning_enabled'"
                ).fetchone()[0]
            ):
                raise PermissionError(
                    "Learning was disabled during consolidation; candidate not published"
                )
            db.execute(
                "INSERT INTO releases VALUES(?,?,?,?,?,?)",
                (
                    identifier,
                    prior,
                    str(target),
                    report["status"],
                    json.dumps(report),
                    time.time(),
                ),
            )
            if passed:
                db.execute(
                    "UPDATE settings SET value=? WHERE key='active_release'",
                    (identifier,),
                )
                db.executemany(
                    "UPDATE feedback SET status='consolidated' WHERE id=?",
                    [(i,) for i in identifiers],
                )
        return report

    def rollback(self, release_id, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError("Explicit rollback authorisation required")
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM releases WHERE id=? AND status=?",
                (release_id, "published"),
            ).fetchone()
            if row is None:
                raise ValueError("Unknown published release")
            path = self.verified_path(row)
            Head(path)
            withdrawn = {
                r[0]
                for r in db.execute("SELECT id FROM feedback WHERE status='withdrawn'")
            }
            if (path / "episodes.jsonl").exists() and any(
                r["feedback_id"] in withdrawn
                for r in read_rows(path / "episodes.jsonl")
            ):
                raise ValueError(
                    "Release contains withdrawn evidence; choose an earlier valid release"
                )
            db.execute(
                "UPDATE settings SET value=? WHERE key='active_release'", (release_id,)
            )
            db.execute(
                "INSERT INTO events(kind,payload,created) VALUES(?,?,?)",
                (
                    "rollback",
                    json.dumps({"target": release_id, "reviewer": reviewer}),
                    time.time(),
                ),
            )
        return self.state()

    def withdraw(self, identifiers, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError(
                "Explicit withdrawal authorisation and reviewer required"
            )
        path = self.active_path()
        if (path / "episodes.jsonl").exists() and any(
            r["feedback_id"] in identifiers for r in read_rows(path / "episodes.jsonl")
        ):
            raise ValueError(
                "Roll back to a version without this evidence before withdrawal"
            )
        known = {r["id"] for r in self.state()["feedback"]}
        if not identifiers or not set(identifiers) <= known:
            raise ValueError("Choose known feedback IDs")
        with self.connect() as db:
            db.executemany(
                "UPDATE feedback SET status='withdrawn' WHERE id=?",
                [(i,) for i in identifiers],
            )
            db.execute(
                "INSERT INTO events(kind,payload,created) VALUES(?,?,?)",
                (
                    "withdrawal",
                    json.dumps({"ids": identifiers, "reviewer": reviewer}),
                    time.time(),
                ),
            )
        return self.state()
