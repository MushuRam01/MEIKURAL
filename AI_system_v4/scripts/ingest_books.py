"""Register user-supplied PDFs and index cited pages locally; never invent musical rules."""

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def checksum(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def initialise(folder):
    folder = Path(folder)
    for name in ("inbox", "sources", "pages"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(folder / "knowledge.sqlite") as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS sources(source_id TEXT PRIMARY KEY,title TEXT NOT NULL,author TEXT,edition TEXT,year INTEGER,
            path TEXT NOT NULL,checksum TEXT NOT NULL UNIQUE,license TEXT,source_url TEXT,review_status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS documents(document_id TEXT PRIMARY KEY,source_id TEXT NOT NULL REFERENCES sources,page_number INTEGER NOT NULL,
            content TEXT NOT NULL,page_image_path TEXT,extraction_status TEXT NOT NULL,visual_review_status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS blocks(block_id TEXT PRIMARY KEY,document_id TEXT NOT NULL REFERENCES documents,content TEXT NOT NULL);
        CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(block_id UNINDEXED,source_id UNINDEXED,page_number UNINDEXED,content);
        CREATE TABLE IF NOT EXISTS concepts(concept_id TEXT PRIMARY KEY,name TEXT NOT NULL,aliases_json TEXT,definition TEXT,document_id TEXT REFERENCES documents,review_status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS raags(raag_id TEXT PRIMARY KEY,canonical_name TEXT NOT NULL,aliases_json TEXT,thaat TEXT);
        CREATE TABLE IF NOT EXISTS raag_rules(rule_id TEXT PRIMARY KEY,raag_id TEXT REFERENCES raags,category TEXT,description TEXT,pattern_json TEXT,strength TEXT,
            exceptions_json TEXT,document_id TEXT REFERENCES documents,review_status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS relationships(edge_id TEXT PRIMARY KEY,subject_id TEXT,relation TEXT,object_id TEXT,document_id TEXT REFERENCES documents,review_status TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS review_queue(item_id TEXT PRIMARY KEY,proposed_rule_json TEXT,source_id TEXT REFERENCES sources,status TEXT NOT NULL,reviewer TEXT);
        """)


def extract_pages(pdf):
    result = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], check=True, capture_output=True
    )
    pages = result.stdout.decode("utf-8", errors="replace").split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    if not pages:
        raise ValueError("PDF has no extractable pages")
    return pages


def ingest(
    folder,
    pdf,
    title,
    source_id=None,
    author=None,
    edition=None,
    license_value=None,
    source_url=None,
):
    folder, pdf = Path(folder), Path(pdf).resolve()
    if not title.strip() or not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        raise ValueError("Supply a PDF file and its title")
    sha = checksum(pdf)
    source_id = source_id or "pdf-" + sha[:24]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", source_id):
        raise ValueError("Use a simple stable source ID")
    initialise(folder)
    with sqlite3.connect(folder / "knowledge.sqlite") as db:
        db.execute("PRAGMA foreign_keys=ON")
        old = db.execute(
            "SELECT source_id,path FROM sources WHERE checksum=?", (sha,)
        ).fetchone()
        if old:
            if checksum(folder / old[1]) != sha:
                raise ValueError("Registered PDF changed")
            return {"status": "already_registered", "source_id": old[0]}
        if db.execute(
            "SELECT 1 FROM sources WHERE source_id=?", (source_id,)
        ).fetchone():
            raise ValueError(
                "Source ID already belongs to another PDF; version the edition"
            )
        pages = extract_pages(pdf)
        destination = folder / "sources" / (sha + ".pdf")
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copyfile(pdf, temporary)
            if checksum(temporary) != sha or checksum(pdf) != sha:
                raise ValueError("PDF changed during ingestion")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        db.execute(
            "INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                source_id,
                title,
                author,
                edition,
                None,
                str(destination.relative_to(folder)),
                sha,
                license_value,
                source_url,
                "source_unreviewed",
            ),
        )
        blocks = 0
        for page, text in enumerate(pages, 1):
            document = source_id + ":page:" + str(page)
            db.execute(
                "INSERT INTO documents VALUES(?,?,?,?,?,?,?)",
                (
                    document,
                    source_id,
                    page,
                    text,
                    None,
                    "text_extracted" if text.strip() else "needs_ocr",
                    "not_reviewed",
                ),
            )
            words = text.split()
            for start in range(0, len(words), 600):
                content = " ".join(words[start : start + 700])
                block = document + ":block:" + str(start // 600)
                db.execute(
                    "INSERT INTO blocks VALUES(?,?,?)", (block, document, content)
                )
                db.execute(
                    "INSERT INTO corpus_fts VALUES(?,?,?,?)",
                    (block, source_id, page, content),
                )
                blocks += 1
                if start + 700 >= len(words):
                    break
        if db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Knowledge foreign-key error")
    return {
        "status": "registered_unreviewed",
        "source_id": source_id,
        "checksum": sha,
        "pages": len(pages),
        "search_blocks": blocks,
        "ocr_pages": sum(not p.strip() for p in pages),
        "rules_created": 0,
        "page_images": "render original PDF pages when needed; visual review pending",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf")
    parser.add_argument("--title")
    parser.add_argument("--source-id")
    parser.add_argument("--author")
    parser.add_argument("--edition")
    parser.add_argument("--license", dest="license_value")
    parser.add_argument("--source-url")
    args = parser.parse_args()
    folder = ROOT / "data/v4/knowledge"
    if args.pdf:
        if not args.title:
            parser.error("--title is required with --pdf")
        result = ingest(
            folder,
            args.pdf,
            args.title,
            args.source_id,
            args.author,
            args.edition,
            args.license_value,
            args.source_url,
        )
    else:
        initialise(folder)
        with sqlite3.connect(folder / "knowledge.sqlite") as db:
            count = db.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        result = {
            "status": "ready_for_user_pdfs",
            "registered_sources": count,
            "inbox": str(folder / "inbox"),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
