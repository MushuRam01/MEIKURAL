"""Opt-in staged labels, protected-source screening, replay and reversible publication."""

import json
import sqlite3
import time
import uuid
from difflib import get_close_matches
from pathlib import Path

import numpy as np
from meikural_v2.common import digest, file_hash, output, read_rows, save_json
from meikural_v2.train import train
from ragsense.feedback.screen import screen


class Ledger:
    def __init__(self, cfg, engine):
        self.cfg = cfg
        self.engine = engine
        self.root = output(cfg) / "learning"
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "ledger.sqlite3"
        with self.connect() as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS feedback(id TEXT PRIMARY KEY,analysis_id TEXT,payload TEXT,status TEXT); CREATE TABLE IF NOT EXISTS releases(id TEXT PRIMARY KEY,path TEXT,payload TEXT);"
            )
            db.execute(
                "INSERT OR IGNORE INTO settings VALUES(?,?)", ("enabled", "false")
            )
            db.execute("INSERT OR IGNORE INTO settings VALUES(?,?)", ("active", "base"))
            db.execute(
                "INSERT OR IGNORE INTO releases VALUES(?,?,?)",
                ("base", str(engine.base), json.dumps({"feedback_ids": []})),
            )

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def state(self):
        with self.connect() as db:
            settings = dict(db.execute("SELECT key,value FROM settings"))
            feedback = [dict(r) for r in db.execute("SELECT * FROM feedback")]
            releases = [dict(r) for r in db.execute("SELECT * FROM releases")]
        for r in feedback + releases:
            r["payload"] = json.loads(r["payload"])
        return {
            "enabled": json.loads(settings["enabled"]),
            "active": settings["active"],
            "feedback": feedback,
            "releases": releases,
        }

    def enable(self, enabled):
        if not isinstance(enabled, bool):
            raise TypeError("Learning switch must be boolean")
        with self.connect() as db:
            db.execute(
                "UPDATE settings SET value=? WHERE key=?",
                (json.dumps(enabled), "enabled"),
            )
        return self.state()

    def active_path(self):
        s = self.state()
        r = next(r for r in s["releases"] if r["id"] == s["active"])
        return Path(r["path"])

    def stage(self, analysis_id, body):
        if not self.state()["enabled"]:
            raise PermissionError("Enable learning review first")
        if not str(body.get("reviewer", "")).strip():
            raise ValueError("Reviewer is required")
        if (
            not isinstance(analysis_id, str)
            or len(analysis_id) != 24
            or any(c not in "0123456789abcdef" for c in analysis_id)
        ):
            raise ValueError("Invalid analysis id")
        path = output(self.cfg) / "analyses" / (analysis_id + ".json")
        result = json.loads(path.read_text())
        label = body.get("label_id")
        new_label = str(body.get("new_label", "")).strip()
        if new_label:
            if label:
                raise ValueError(
                    "Choose an existing concept or a provisional new one, not both"
                )
            normal = "".join(ch for ch in new_label.casefold() if ch.isalnum())
            if len(normal) < 2 or len(new_label) > 100:
                raise ValueError("Provide a clear provisional concept name")
            reserved = {
                "".join(
                    ch
                    for ch in r["final_label"]["name_canonical"].casefold()
                    if ch.isalnum()
                )
                for r in self.engine.catalog.records.values()
                if r.get("final_label")
            }
            existing = {
                "".join(ch for ch in name.casefold() if ch.isalnum())
                for name in self.engine.model.names.values()
            }
            if (
                normal in reserved
                or normal in existing
                or get_close_matches(normal, reserved | existing, n=1, cutoff=0.9)
            ):
                raise ValueError(
                    "Existing or withheld concept name: use an existing label or a separately reviewed label-map version"
                )
            label = "user-provisional:" + digest(normal)[:20]
        elif label not in self.engine.model.labels:
            raise ValueError(
                "Choose an existing concept or name a provisional new concept"
            )
        start = float(body.get("start_s", 0))
        end = float(body.get("end_s", result["duration_s"]))
        if (
            not np.isfinite(start + end)
            or not 0 <= start < end <= result["duration_s"] + 0.001
        ):
            raise ValueError("Invalid real-audio interval")
        payload = {
            "reviewer": str(body["reviewer"]).strip(),
            "label_id": label,
            "new_label": new_label or None,
            "start_s": start,
            "end_s": end,
            "analysis_sha256": file_hash(path),
            "source_path": result["audio_path"],
            "file_checksum": result["file_checksum"],
            "notes": str(body.get("notes", "")),
            "created": time.time(),
        }
        identifier = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO feedback VALUES(?,?,?,?)",
                (identifier, analysis_id, json.dumps(payload), "staged"),
            )
        return identifier

    def consolidate(self, ids, reviewer, authorised=False, progress=None):
        state = self.state()
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError("Explicit authorisation and reviewer required")
        if not state["enabled"]:
            raise PermissionError("Learning disabled")
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Select unique staged feedback")
        selected = [
            r for r in state["feedback"] if r["id"] in ids and r["status"] == "staged"
        ]
        if len(selected) != len(ids):
            raise ValueError("Feedback not staged or unknown")
        prior = state["active"]
        previous = next(r for r in state["releases"] if r["id"] == prior)
        old_ids = previous["payload"]["feedback_ids"]
        all_feedback = [r for r in state["feedback"] if r["id"] in old_ids] + selected
        X = []
        M = []
        rows = []
        new_names = {}
        episodes = []
        group_labels = {}
        for feedback in all_feedback:
            p = feedback["payload"]
            if p.get("new_label"):
                new_names[p["label_id"]] = p["new_label"] + " (provisional)"
            path = output(self.cfg) / "analyses" / (feedback["analysis_id"] + ".json")
            if (
                file_hash(path) != p["analysis_sha256"]
                or file_hash(p["source_path"]) != p["file_checksum"]
            ):
                raise ValueError("Reviewed audio/analysis changed")
            result = json.loads(path.read_text())
            if result["feature_protocol"] != self.engine.release["feature_protocol"]:
                raise ValueError("Feedback feature protocol differs")
            if feedback in selected:
                if progress:
                    progress(
                        "Checking source overlap and protected evaluation identities"
                    )
                admission = screen(p["source_path"], self.engine, self.root / "screens")
                if admission["status"] != "screened_learning_candidate":
                    raise ValueError(
                        "Learning admission refused: " + admission["reason"]
                    )
            else:
                admission = next(
                    e
                    for e in read_rows(self.engine.base / "episodes.jsonl")
                    if e["feedback_id"] == feedback["id"]
                )
            group = admission["evidence_group"]
            if group in group_labels:
                raise ValueError(
                    "Select one label interval per independent parent per release; review duplicate/conflicting feedback"
                )
            group_labels[group] = p["label_id"]
            features = path.with_suffix(".features.npz")
            if file_hash(features) != result["learning_features_sha256"]:
                raise ValueError("Feedback features changed")
            with np.load(features, allow_pickle=False) as f:
                chosen = np.flatnonzero(
                    (f["start_s"] >= p["start_s"]) & (f["end_s"] <= p["end_s"] + 0.001)
                )
                if not len(chosen):
                    raise ValueError(
                        "Interval contains no complete usable model windows"
                    )
                X.extend(f["X"][chosen])
                M.extend(f["M"][chosen])
                for i in chosen:
                    rows.append(
                        {
                            "inventory_id": "feedback-" + feedback["id"],
                            "evidence_group": group,
                            "label_id": p["label_id"],
                            "role": "train",
                            "valid_duration_s": float(f["end_s"][i] - f["start_s"][i]),
                            "start_s": float(f["start_s"][i]),
                            "end_s": float(f["end_s"][i]),
                            "source_path": p["source_path"],
                            "file_checksum": p["file_checksum"],
                        }
                    )
            episodes.append(
                {
                    "feedback_id": feedback["id"],
                    "evidence_group": group,
                    "file_checksum": p["file_checksum"],
                    "audio_fingerprint": admission.get("audio_fingerprint"),
                }
            )
        identifier = "release-" + uuid.uuid4().hex[:12]
        target = self.root / "releases" / identifier
        if progress:
            progress(
                "Training candidate with original-data replay; no evaluation fitting"
            )
        report = train(
            self.cfg,
            extra={
                "X": np.stack(X),
                "M": np.stack(M),
                "rows": rows,
                "names": new_names,
            },
            target=target,
            chosen=self.engine.model.meta["kind"],
        )
        old = self.engine.release["metrics"]
        drop = self.cfg["feedback"]["maximum_regression_drop"]
        passed = all(
            report["metrics"][role][metric] >= old[role][metric] - drop
            for role in ["selection", "calibration"]
            for metric in ["accuracy", "macro_recall"]
        )
        save_json(
            target / "regression.json",
            {
                "passed": passed,
                "previous": old,
                "candidate": report["metrics"],
                "maximum_drop": drop,
            },
        )
        if not passed:
            raise ValueError(
                "Candidate failed development regression; active model unchanged"
            )
        from ragsense.common import write_rows

        write_rows(target / "episodes.jsonl", episodes)
        marker = json.loads((target / "COMPLETE").read_text())
        marker["episodes_sha256"] = file_hash(target / "episodes.jsonl")
        save_json(target / "COMPLETE", marker)
        # Verify every payload before making it discoverable as an active release.
        from meikural_v2.engine import Engine

        Engine(self.cfg, target)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = dict(db.execute("SELECT key,value FROM settings"))
            if current["active"] != prior or not json.loads(current["enabled"]):
                raise ValueError(
                    "Active release or learning permission changed during fitting"
                )
            if any(
                db.execute("SELECT status FROM feedback WHERE id=?", (i,)).fetchone()[0]
                != "staged"
                for i in ids
            ):
                raise ValueError("Feedback changed during fitting")
            db.execute(
                "INSERT INTO releases VALUES(?,?,?)",
                (
                    identifier,
                    str(target),
                    json.dumps(
                        {
                            "feedback_ids": old_ids + ids,
                            "reviewer": reviewer,
                            "parent": prior,
                        }
                    ),
                ),
            )
            db.execute(
                "UPDATE settings SET value=? WHERE key=?", (identifier, "active")
            )
            db.executemany(
                "UPDATE feedback SET status='consolidated' WHERE id=?",
                [(i,) for i in ids],
            )
        return {
            "id": identifier,
            "status": "published",
            "regression": report["metrics"],
        }

    def rollback(self, identifier, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError(
                "Explicit rollback authorisation and reviewer required"
            )
        state = self.state()
        release = next((r for r in state["releases"] if r["id"] == identifier), None)
        if release is None:
            raise ValueError("Unknown published release")
        withdrawn = {r["id"] for r in state["feedback"] if r["status"] == "withdrawn"}
        if withdrawn.intersection(release["payload"]["feedback_ids"]):
            raise ValueError("Release contains withdrawn feedback")
        from meikural_v2.engine import Engine

        Engine(self.cfg, release["path"])
        with self.connect() as db:
            db.execute(
                "UPDATE settings SET value=? WHERE key=?", (identifier, "active")
            )
        return self.state()

    def withdraw(self, identifiers, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError(
                "Explicit withdrawal authorisation and reviewer required"
            )
        state = self.state()
        ids = set(identifiers)
        if not ids or not ids <= {r["id"] for r in state["feedback"]}:
            raise ValueError("Select known feedback")
        active = next(r for r in state["releases"] if r["id"] == state["active"])
        if ids.intersection(active["payload"]["feedback_ids"]):
            raise ValueError(
                "Roll back to a release without this feedback before withdrawing it"
            )
        with self.connect() as db:
            db.executemany(
                "UPDATE feedback SET status='withdrawn' WHERE id=?", [(i,) for i in ids]
            )
        return self.state()
