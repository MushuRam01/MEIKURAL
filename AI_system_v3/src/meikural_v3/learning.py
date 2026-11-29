"""Explicit screened feedback, replay fitting, regression, atomic activation and withdrawal."""

import json
import sqlite3
import time
import uuid
from difflib import get_close_matches
from pathlib import Path

from ragsense.feedback.screen import screen

from meikural_v3.common import digest, file_hash, output, save_json, writer


def active_path(cfg):
    path = output(cfg) / "learning/ledger.sqlite3"
    if not path.exists():
        return output(cfg) / "models"
    with sqlite3.connect(path) as db:
        row = db.execute("SELECT value FROM settings WHERE key='active'").fetchone()
    if not row:
        return output(cfg) / "models"
    pointer = json.loads(row[0])
    selected = Path(pointer["path"]).resolve()
    if (
        not selected.is_relative_to(output(cfg))
        or file_hash(selected / "release.json") != pointer["sha256"]
    ):
        raise ValueError("Active release pointer corruption")
    return selected


class Ledger:
    def __init__(self, cfg, engine):
        self.cfg, self.engine = cfg, engine
        self.root = output(cfg) / "learning"
        self.root.mkdir(exist_ok=True)
        self.db_path = self.root / "ledger.sqlite3"
        with self.connect() as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS feedback(id TEXT PRIMARY KEY,payload TEXT,status TEXT); CREATE TABLE IF NOT EXISTS releases(id TEXT PRIMARY KEY,path TEXT,payload TEXT);"
            )
            db.execute("INSERT OR IGNORE INTO settings VALUES('enabled','false')")
            if engine.release:
                db.execute(
                    "INSERT OR IGNORE INTO releases VALUES(?,?,?)",
                    (
                        engine.release["identity"],
                        str(engine.base),
                        json.dumps({"feedback_ids": engine.release["learning_ids"]}),
                    ),
                )

    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def state(self):
        with self.connect() as db:
            enabled = json.loads(
                db.execute("SELECT value FROM settings WHERE key='enabled'").fetchone()[
                    0
                ]
            )
            feedback = [dict(r) for r in db.execute("SELECT * FROM feedback")]
            releases = [dict(r) for r in db.execute("SELECT * FROM releases")]
        for row in feedback + releases:
            row["payload"] = json.loads(row["payload"])
        return {
            "enabled": enabled,
            "feedback": feedback,
            "releases": releases,
            "active_path": str(active_path(self.cfg)),
        }

    def enable(self, value):
        if type(value) is not bool:
            raise ValueError("Learning opt-in must be boolean")
        with self.connect() as db:
            db.execute(
                "UPDATE settings SET value=? WHERE key='enabled'", (json.dumps(value),)
            )
        return self.state()

    def stage(self, body):
        if (
            not self.state()["enabled"]
            or not isinstance(body.get("reviewer"), str)
            or not body["reviewer"].strip()
        ):
            raise PermissionError("Opt-in and named reviewer required")
        result = self.engine.saved(body["analysis_id"])
        private = self.engine.saved(body["analysis_id"], private=True)
        if result["protected"] or self.engine.origin(private["path"])["protected"]:
            raise PermissionError("Protected evaluation material cannot enter learning")
        kind = body.get("kind", "raag_label")
        if kind not in ("raag_label", "section", "role", "tonic", "unsure"):
            raise ValueError("Unknown feedback type")
        label = body.get("label_id")
        new = str(body.get("new_label", "")).strip()
        if kind == "raag_label":
            if new:
                normal = "".join(c for c in new.casefold() if c.isalnum())
                reserved = {
                    "".join(
                        c
                        for c in r["final_label"]["name_canonical"].casefold()
                        if c.isalnum()
                    )
                    for r in self.engine.catalog.records.values()
                    if r.get("final_label")
                }
                if (
                    label
                    or len(normal) < 2
                    or len(new) > 100
                    or normal in reserved
                    or get_close_matches(normal, reserved, n=1, cutoff=0.85)
                ):
                    raise ValueError(
                        "Existing/withheld/near-alias concept requires reviewed label-map handling"
                    )
                label = "user-provisional:" + digest(normal)[:20]
            elif label not in self.engine.registry.labels:
                raise ValueError(
                    "Choose an existing concept or explicit new provisional name"
                )
        start = float(body.get("start_s", 0))
        end = float(body.get("end_s", result["duration_s"]))
        if not 0 <= start < end <= result["duration_s"]:
            raise ValueError("Invalid interval")
        identifier = uuid.uuid4().hex
        payload = {
            "analysis_id": result["analysis_id"],
            "analysis_hash": digest(result),
            "path": private["path"],
            "checksum": file_hash(private["path"]),
            "receipt": private["receipt"],
            "receipt_sha256": file_hash(private["receipt"]),
            "reviewer": body["reviewer"],
            "kind": kind,
            "label_id": label,
            "new_label": new or None,
            "start_s": start,
            "end_s": end,
            "created": time.time(),
            "notes": str(body.get("notes", ""))[:4000],
        }
        with self.connect() as db:
            db.execute(
                "INSERT INTO feedback VALUES(?,?,?)",
                (identifier, json.dumps(payload), "staged"),
            )
        return identifier

    def consolidate(self, ids, reviewer, authorised=False):
        if (
            authorised is not True
            or not str(reviewer).strip()
            or not self.state()["enabled"]
        ):
            raise PermissionError(
                "Explicit consolidation authorisation, reviewer and opt-in required"
            )
        if (
            not self.engine.release
            or self.engine.release["smoke"]
            or self.engine.release.get("limited_experiment")
            or self.cfg.get("fixed_epoch_refit")
        ):
            raise ValueError("A complete non-smoke base release is required")
        self.engine.registry.assert_external_stable()
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Unique staged feedback IDs required")
        from meikural_v3.engine import Engine
        from meikural_v3.evaluation import build_memory, calibrate, evaluate
        from meikural_v3.training import fit

        with writer(self.root / ".consolidate.lock"):
            state = self.state()
            chosen = [
                r
                for r in state["feedback"]
                if r["id"] in ids and r["status"] == "staged"
            ]
            if len(chosen) != len(ids):
                raise ValueError("Unknown or non-staged feedback")
            old_pointer = str(active_path(self.cfg))
            extra = list(self.engine.release.get("extra_rows", []))
            groups = {r["evidence_group"] for r in extra}
            for row in chosen:
                p = row["payload"]
                if p["kind"] != "raag_label":
                    raise ValueError(
                        "Section/role/Sa notes require independently reviewed task supervision; not ordinary raag consolidation"
                    )
                if (
                    file_hash(p["path"]) != p["checksum"]
                    or file_hash(p["receipt"]) != p["receipt_sha256"]
                    or digest(self.engine.saved(p["analysis_id"])) != p["analysis_hash"]
                ):
                    raise ValueError("Reviewed source/analysis/features changed")
                receipt = json.loads(Path(p["receipt"]).read_text())
                if p["start_s"] != 0 or abs(p["end_s"] - receipt["duration_s"]) > 0.001:
                    raise ValueError(
                        "V3 MIL consolidation currently requires a reviewed whole-performance label"
                    )
                self.engine.features.validate(receipt)
                admission = screen(p["path"], self.engine, self.root / "screens")
                if admission["status"] != "screened_learning_candidate":
                    raise PermissionError("Admission refused: " + admission["reason"])
                group = admission["evidence_group"]
                if group in groups:
                    raise ValueError("Duplicate/conflicting independent parent")
                groups.add(group)
                extra.append(
                    {
                        "inventory_id": "feedback-" + row["id"],
                        "feedback_id": row["id"],
                        "file_checksum": p["checksum"],
                        "source_path": p["path"],
                        "evidence_group": group,
                        "label_id": p["label_id"],
                        "label": p["new_label"]
                        or self.engine.registry.names[p["label_id"]],
                        "role": "fit",
                        "audio_fingerprint": admission["audio_fingerprint"],
                        "admission_sha256": digest(admission),
                    }
                )
            version = self.cfg["version"] + "_learning_" + uuid.uuid4().hex[:10]
            cfg = dict(self.cfg, version=version)
            target = self.root / "candidates" / version
            fit(
                cfg,
                target=target,
                extra=extra,
                teacher={"config": self.engine.cfg, "path": str(self.engine.base)},
            )
            build_memory(cfg, target)
            calibrate(cfg, target)
            prior = evaluate(self.engine.cfg, base=self.engine.base)
            candidate = evaluate(cfg, base=target)
            drop = self.cfg["learning"]["maximum_regression_drop"]
            passing = not candidate["failures"] and all(
                candidate[k] >= prior[k] - drop for k in ("top1", "macro_recall")
            )
            save_json(
                target / "regression.json",
                {"passed": passing, "before": prior, "after": candidate},
            )
            if not passing:
                raise ValueError(
                    "Candidate failed regression; active release unchanged"
                )
            if cfg.get("geometry_enabled"):
                from meikural_v3.geometry import build_geometry

                build_geometry(cfg, target)
            Engine(self.cfg, target)
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                enabled = json.loads(
                    db.execute(
                        "SELECT value FROM settings WHERE key='enabled'"
                    ).fetchone()[0]
                )
                current = {
                    r[0]: r[1] for r in db.execute("SELECT id,status FROM feedback")
                }
                if (
                    not enabled
                    or str(active_path(self.cfg)) != old_pointer
                    or any(current.get(i) != "staged" for i in ids)
                ):
                    raise ValueError(
                        "Learning permissions, active release or feedback changed"
                    )
                release = json.loads((target / "release.json").read_text())
                db.execute(
                    "INSERT INTO releases VALUES(?,?,?)",
                    (
                        release["identity"],
                        str(target),
                        json.dumps({"feedback_ids": release["learning_ids"]}),
                    ),
                )
                db.executemany(
                    "UPDATE feedback SET status='consolidated' WHERE id=?",
                    [(i,) for i in ids],
                )
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES('active',?)",
                    (
                        json.dumps(
                            {
                                "path": str(target),
                                "sha256": file_hash(target / "release.json"),
                            }
                        ),
                    ),
                )
            return {
                "version": version,
                "active": str(target),
                "accepted_identity_enabled": False,
            }

    def observe(self, analysis_id):
        if (
            not self.state()["enabled"]
            or not self.engine.release
            or self.engine.release["smoke"]
        ):
            raise PermissionError("Opt-in and a complete trained release required")
        result = self.engine.saved(analysis_id)
        private = self.engine.saved(analysis_id, private=True)
        if result["protected"] or private.get("embedding") is None:
            raise PermissionError("Protected or unencoded observation")
        admission = screen(private["path"], self.engine, self.root / "screens")
        if (
            admission["status"] != "screened_learning_candidate"
            or admission["evidence_group"] in self.engine.release["fit_groups"]
        ):
            raise PermissionError(
                "Independent-source admission refused: " + admission["reason"]
            )
        self.engine.features.validate(json.loads(Path(private["receipt"]).read_text()))
        destination = (
            output(self.cfg)
            / "discovery/observations"
            / (digest(admission["evidence_group"]) + ".json")
        )
        if destination.exists():
            raise ValueError("Parent already represented in discovery")
        save_json(
            destination,
            {
                "analysis_id": analysis_id,
                "path": private["path"],
                "checksum": result["input_sha256"],
                "parent": admission["evidence_group"],
                "protected": False,
                "release_id": result["release_id"],
                "embedding": private["embedding"],
                "admission_sha256": digest(admission),
                "reviewed_artists": None,
            },
        )
        return {"status": "eligible_unresolved", "analysis_id": analysis_id}

    def rollback(self, release_id, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError(
                "Explicit rollback authorisation and reviewer required"
            )
        state = self.state()
        row = next((r for r in state["releases"] if r["id"] == release_id), None)
        withdrawn = {r["id"] for r in state["feedback"] if r["status"] == "withdrawn"}
        if not row or withdrawn.intersection(row["payload"]["feedback_ids"]):
            raise ValueError("Unknown release or withdrawn evidence")
        from meikural_v3.engine import Engine

        Engine(self.cfg, row["path"])
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            withdrawn = {
                r[0]
                for r in db.execute("SELECT id FROM feedback WHERE status='withdrawn'")
            }
            if withdrawn.intersection(row["payload"]["feedback_ids"]):
                raise ValueError("Feedback was withdrawn during rollback")
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES('active',?)",
                (
                    json.dumps(
                        {
                            "path": row["path"],
                            "sha256": file_hash(Path(row["path"]) / "release.json"),
                        }
                    ),
                ),
            )
        return self.state()

    def withdraw(self, identifier, reviewer, authorised=False):
        if authorised is not True or not str(reviewer).strip():
            raise PermissionError("Explicit withdrawal authorisation required")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = active_path(self.cfg) / "release.json"
            if (
                current.exists()
                and identifier in json.loads(current.read_text())["learning_ids"]
            ):
                raise ValueError("Roll back to an unaffected release before withdrawal")
            if (
                db.execute(
                    "UPDATE feedback SET status='withdrawn' WHERE id=?", (identifier,)
                ).rowcount
                != 1
            ):
                raise ValueError("Unknown feedback")
        return self.state()
