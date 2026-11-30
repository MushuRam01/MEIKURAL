"""Local source-backed search. Text files use line citations, never invented PDF pages."""

import hashlib
import re
import sqlite3
import subprocess

from ragsense.common import atomic_text
from scripts.ingest_books import initialise

from meikural.common import ROOT, artifacts, file_hash


class Knowledge:
    def __init__(self):
        self.folder = ROOT / "data/v4/knowledge"
        initialise(self.folder)
        with self.connect() as db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS locations(document_id TEXT PRIMARY KEY REFERENCES documents,kind TEXT NOT NULL,start_line INTEGER,end_line INTEGER); CREATE TABLE IF NOT EXISTS source_links(raag_id TEXT,block_id TEXT,review_status TEXT,PRIMARY KEY(raag_id,block_id));"
            )

    def connect(self):
        db = sqlite3.connect(self.folder / "knowledge.sqlite")
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def ingest_text(self, path, title, source_id=None):
        path = path.resolve()
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8")
        lines = text.splitlines()
        if not text.strip():
            raise ValueError("Text source is empty; retry after download completes")
        if file_hash(path) != sha:
            raise ValueError("Text source changed during ingestion; retry")
        source_id = source_id or "text-" + sha[:24]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", source_id):
            raise ValueError("Use a simple stable source ID")
        with self.connect() as db:
            old = db.execute(
                "SELECT * FROM sources WHERE checksum=?", (sha,)
            ).fetchone()
            if old:
                if file_hash(self.folder / old["path"]) != sha:
                    raise ValueError("Registered text source changed")
                return {"status": "already_registered", "source_id": old["source_id"]}
            if db.execute(
                "SELECT 1 FROM sources WHERE source_id=?", (source_id,)
            ).fetchone():
                raise ValueError("Changed text source requires new source ID")
            target = self.folder / "sources" / (sha + ".txt")
            if not target.exists():
                atomic_text(target, text)
            if file_hash(target) != sha:
                raise ValueError("Registered text snapshot changed")
            db.execute(
                "INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    source_id,
                    title,
                    None,
                    None,
                    None,
                    str(target.relative_to(self.folder)),
                    sha,
                    None,
                    None,
                    "source_unreviewed",
                ),
            )
            start = 0
            number = 0
            while start < len(lines):
                end = start
                words = 0
                while end < len(lines) and words < 700:
                    words += len(lines[end].split())
                    end += 1
                number += 1
                document = f"{source_id}:lines:{start + 1}-{end}"
                content = "\n".join(lines[start:end])
                block = document + ":block:0"
                db.execute(
                    "INSERT INTO documents VALUES(?,?,?,?,?,?,?)",
                    (
                        document,
                        source_id,
                        0,
                        content,
                        None,
                        "text_lines_no_pdf_pages",
                        "not_reviewed",
                    ),
                )
                db.execute(
                    "INSERT INTO locations VALUES(?,?,?,?)",
                    (document, "lines", start + 1, end),
                )
                db.execute(
                    "INSERT INTO blocks VALUES(?,?,?)", (block, document, content)
                )
                db.execute(
                    "INSERT INTO corpus_fts VALUES(?,?,?,?)",
                    (
                        block,
                        source_id,
                        "lines:" + str(start + 1) + "-" + str(end),
                        content,
                    ),
                )
                if end == len(lines):
                    break
                back = end
                overlap = 0
                while back > start + 1 and overlap < 100:
                    back -= 1
                    overlap += len(lines[back].split())
                start = max(start + 1, back)
        return {
            "status": "registered_unreviewed",
            "source_id": source_id,
            "line_blocks": number,
            "rules_created": 0,
        }

    def ingest_web_text(self):
        results, errors = [], []
        for path in sorted((self.folder / "web_text").rglob("*.txt")):
            relative = path.relative_to(self.folder).as_posix()
            try:
                if path.is_symlink():
                    raise ValueError("Web-text intake requires regular files")
                result = self.ingest_text(path, relative)
                results.append({"file": relative, **result})
            except (OSError, ValueError) as error:
                errors.append({"file": relative, "reason": str(error)})
        return {
            "status": "partial" if errors else "ok",
            "scanned_files": len(results) + len(errors),
            "imported": sum(r["status"] == "registered_unreviewed" for r in results),
            "already_registered": sum(
                r["status"] == "already_registered" for r in results
            ),
            "sources": results,
            "errors": errors,
            "rules_created": 0,
        }

    def search(self, query, k=5):
        if not 1 <= k <= 10:
            raise ValueError("Corpus k must be1..10")
        tokens = re.findall(r"[^\W_]+", query, flags=re.UNICODE)[:16]
        if not tokens:
            return {"passages": []}
        expression = " OR ".join('"' + t + '"' for t in tokens)
        with self.connect() as db:
            results = db.execute(
                "SELECT block_id,source_id,page_number,content,snippet(corpus_fts,3,'','',' … ',64) excerpt FROM corpus_fts WHERE corpus_fts MATCH ? ORDER BY bm25(corpus_fts) LIMIT ?",
                (expression, k),
            ).fetchall()
            passages = []
            for r in results:
                block = db.execute(
                    "SELECT document_id FROM blocks WHERE block_id=?", (r["block_id"],)
                ).fetchone()
                doc = block[0]
                location = db.execute(
                    "SELECT * FROM locations WHERE document_id=?", (doc,)
                ).fetchone()
                citation = (
                    {
                        "kind": "lines",
                        "start": location["start_line"],
                        "end": location["end_line"],
                    }
                    if location
                    else {"kind": "pdf_page", "page": int(r["page_number"])}
                )
                passages.append(
                    {
                        "block_id": r["block_id"],
                        "document_id": doc,
                        "source_id": r["source_id"],
                        "citation": citation,
                        "text": r["content"],
                        "matched_excerpt": r["excerpt"],
                        "source_sha256": self.source(r["source_id"])["checksum"],
                        "review_status": "source_unreviewed",
                    }
                )
        return {
            "passages": passages,
            "warning": "Extracted sources may omit notation; source claims need interpretation and review",
        }

    def source(self, source_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM sources WHERE source_id=?", (source_id,)
            ).fetchone()
        if not row:
            raise ValueError("Unknown source ID")
        result = dict(row)
        if file_hash(self.folder / result["path"]) != result["checksum"]:
            raise ValueError("Registered source changed")
        return result

    def page(self, document_id):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM documents WHERE document_id=?", (document_id,)
            ).fetchone()
            location = db.execute(
                "SELECT * FROM locations WHERE document_id=?", (document_id,)
            ).fetchone()
        if not row:
            raise ValueError("Unknown document ID")
        result = dict(row)
        source = self.source(result["source_id"])
        if location:
            result["page_number"] = None
            result["citation"] = {
                "kind": "lines",
                "start": location["start_line"],
                "end": location["end_line"],
            }
        else:
            result["citation"] = {"kind": "pdf_page", "page": result["page_number"]}
            target = artifacts() / "pages" / document_id.replace(":", "_")
            target.parent.mkdir(exist_ok=True)
            png = target.with_suffix(".png")
            if not png.exists():
                subprocess.run(
                    [
                        "pdftoppm",
                        "-f",
                        str(result["page_number"]),
                        "-l",
                        str(result["page_number"]),
                        "-scale-to",
                        "1400",
                        "-singlefile",
                        "-png",
                        str(self.folder / source["path"]),
                        str(target),
                    ],
                    capture_output=True,
                    check=True,
                    timeout=30,
                )
            result["image_file"] = str(png)
        return result

    def structured(self, table, column, value):
        allowed = {
            "raag_rules": ("raag_id",),
            "concepts": ("name",),
            "relationships": ("subject_id",),
            "raags": ("raag_id",),
        }
        if table not in allowed or column not in allowed[table]:
            raise ValueError("Unsupported knowledge lookup")
        with self.connect() as db:
            rows = [
                dict(r)
                for r in db.execute(
                    f"SELECT * FROM {table} WHERE {column}=? LIMIT 30", (value,)
                )
            ]
        return {
            "entries": rows,
            "status": "ok" if rows else "unavailable",
            "reason": None
            if rows
            else "No reviewed/source-backed structured entries supplied; search original sources instead",
        }

    def coverage(self, raag):
        with self.connect() as db:
            rules = db.execute(
                "SELECT review_status,COUNT(*) n FROM raag_rules WHERE raag_id=? GROUP BY review_status",
                (raag,),
            ).fetchall()
            links = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM source_links WHERE raag_id=?", (raag,)
                )
            ]
        return {
            "raag_id": raag,
            "structured_rules_by_review": {r["review_status"]: r["n"] for r in rules},
            "source_links": links,
            "missing_reviewed_rules": not any(
                r["review_status"] == "reviewed" for r in rules
            ),
        }

    def seed_links(self, labels):
        """Source pointers for ten concepts; this extracts no musical rules."""
        count = 0
        with self.connect() as db:
            for label in labels:
                found = self.search(label["name"], 2)["passages"]
                if not found:
                    continue
                db.execute(
                    "INSERT OR IGNORE INTO raags VALUES(?,?,?,?)",
                    (label["concept_id"], label["name"], "[]", None),
                )
                for passage in found:
                    db.execute(
                        "INSERT OR IGNORE INTO source_links VALUES(?,?,?)",
                        (
                            label["concept_id"],
                            passage["block_id"],
                            "unreviewed_source_pointer",
                        ),
                    )
                count += 1
                if count >= 10:
                    break
        return {"raag_source_entries": count, "musical_rules_created": 0}
