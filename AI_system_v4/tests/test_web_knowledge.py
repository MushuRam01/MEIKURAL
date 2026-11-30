"""New local text uses the same cited search/source/page tools as the books."""

import hashlib
from pathlib import Path

import pytest
from meikural import knowledge
from meikural.tools import Tools, catalogue


@pytest.fixture
def books(tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "ROOT", tmp_path)
    result = knowledge.Knowledge()
    (result.folder / "web_text").mkdir()
    return result


def write_source(books, name="raag.txt", text=None):
    path = books.folder / "web_text" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        (
            text
            or "Title: FixtureDeshkar\r\nSource URL: https://example.test/raag\r\nReview status: unreviewed\r\n\r\nFixtureDeshkar differs in this source example.\r\n"
        ).encode("utf-8")
    )
    return path


def test_web_text_is_citable_through_actual_agent_tools(books):
    path = write_source(books)
    raw = path.read_bytes()
    result = books.ingest_web_text()
    assert result["imported"] == 1 and result["rules_created"] == 0
    tools = Tools.__new__(Tools)
    tools.books, tools.catalogue = books, catalogue()
    found = tools.call(
        "search_corpus", {"query": "FixtureDeshkar", "k": 1}, "knowledge"
    )
    passage = found["measurements"]["passages"][0]
    source = tools.call("get_source", {"source_id": passage["source_id"]}, "knowledge")[
        "measurements"
    ]
    page = tools.call("get_page", {"document_id": passage["document_id"]}, "knowledge")[
        "measurements"
    ]
    assert page["citation"] == {"kind": "lines", "start": 1, "end": 5}
    assert page["page_number"] is None and "image_file" not in page
    assert page["content"].splitlines() == raw.decode().splitlines()
    assert source["title"] == "web_text/raag.txt"
    assert (books.folder / source["path"]).read_bytes() == raw
    assert source["checksum"] == hashlib.sha256(raw).hexdigest()
    assert source["review_status"] == "source_unreviewed"
    assert path.read_bytes() == raw
    with books.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM raag_rules").fetchone()[0] == 0


def test_recursive_intake_deduplicates_and_preserves_existing_books(books):
    prior = books.folder / "inbox" / "book.txt"
    prior.write_text("PreviousBookToken")
    books.ingest_text(prior, "Existing book", "existing_book")
    path = write_source(books)
    duplicate = write_source(books, "nested/copy.txt", path.read_text())
    # Keep bytes identical even across line-ending differences in text reads.
    duplicate.write_bytes(path.read_bytes())
    first = books.ingest_web_text()
    assert first["scanned_files"] == 2 and first["imported"] == 1
    assert first["already_registered"] == 1
    assert books.ingest_web_text()["already_registered"] == 2
    assert (
        books.search("PreviousBookToken")["passages"][0]["source_id"] == "existing_book"
    )
    with books.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 2


def test_changed_original_creates_version_and_old_citation_stays_valid(books):
    path = write_source(books)
    books.ingest_web_text()
    prior = books.search("FixtureDeshkar")["passages"][0]
    old = books.page(prior["document_id"])["content"]
    path.write_text("Title: FixtureUpdate\nNew text for this source.")
    result = books.ingest_web_text()
    assert result["imported"] == 1
    assert result["sources"][0]["source_id"] != prior["source_id"]
    assert books.page(prior["document_id"])["content"] == old
    assert books.search("FixtureUpdate")["passages"]


def test_corrupted_registered_snapshot_is_refused_not_repaired(books):
    write_source(books)
    result = books.ingest_web_text()
    source = books.source(result["sources"][0]["source_id"])
    snapshot = books.folder / source["path"]
    snapshot.write_text("corruption")
    again = books.ingest_web_text()
    assert again["status"] == "partial" and len(again["errors"]) == 1
    assert "Registered text source changed" in again["errors"][0]["reason"]
    assert snapshot.read_text() == "corruption"


def test_bad_or_in_progress_files_do_not_block_other_sources(books):
    write_source(books)
    (books.folder / "web_text" / "empty.txt").touch()
    (books.folder / "web_text" / "bad.txt").write_bytes(b"\xff")
    (books.folder / "web_text" / "link.txt").symlink_to(
        books.folder / "web_text" / "raag.txt"
    )
    report = books.ingest_web_text()
    assert report["status"] == "partial" and report["imported"] == 1
    assert len(report["errors"]) == 3


def test_file_changing_during_read_is_not_registered(books, monkeypatch):
    path = write_source(books)
    actual_hash = knowledge.file_hash
    monkeypatch.setattr(
        knowledge,
        "file_hash",
        lambda p: "changed" if Path(p) == path else actual_hash(p),
    )
    report = books.ingest_web_text()
    assert report["status"] == "partial" and report["imported"] == 0
    assert "changed during ingestion" in report["errors"][0]["reason"]
    with books.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 0
