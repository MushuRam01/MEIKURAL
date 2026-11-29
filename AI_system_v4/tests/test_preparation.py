import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    path = ROOT / "AI_system_v4/scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture
def prep():
    return module("prepare_dataset")


@pytest.fixture
def settings():
    return json.loads((ROOT / "AI_system_v4/configs/dataset.json").read_text())


def test_v4_tail_masks_and_overlap_weights(prep, settings):
    for seconds, expected in [(40, 3), (30, 2), (20.04, 2), (5, 1), (4.9, 0)]:
        total = round(seconds * 22050)
        rows = prep.chunks_for("one", total, settings)
        assert len(rows) == expected
        if rows:
            assert sum(r["overlap_weight_seconds"] for r in rows) == pytest.approx(
                seconds
            )
        for r in rows:
            assert r["start_sample"] >= 0 and r["valid_samples"] >= 5 * 22050
            assert r["valid_samples"] + r["right_padding_samples"] == 30 * 22050
            assert r["stft_shape"] == [240, 1292]
            assert 0 < r["valid_stft_frame_interval"][1] <= 1292


def fake_source(prep, tmp_path, role="fit", saraga=False):
    original = tmp_path / "original"
    original.mkdir(exist_ok=True)
    audio = original / "misleading_name.mp3.mp3"
    audio.write_bytes(b"fixture audio")
    stage = {
        "final_label": {"concept_id": "label-a", "name_canonical": "A"},
        "parent_recording_id": "parent-a",
        "leakage_group": "group-a",
        "combined_split": "train",
        "all_artists": [],
    }
    active = {"role": role, "evidence_group": "group-a"}
    registry = SimpleNamespace(
        catalog=SimpleNamespace(records={"asset-a": stage}, allowed=lambda row: True),
        by_id={"asset-a": active},
    )
    source = {
        "inventory_id": "asset-a",
        "source_path": str(audio),
        "file_checksum": prep.file_hash(audio),
        "related_files": [],
        "original": {
            "annotations": {"tonic_hz": 220.0},
            "source_dataset": "hf",
            "source_video_id": "video-id",
            "raag_labels": [],
        },
    }
    if saraga:
        tonic = original / "normal_name.ctonic.txt"
        tonic.write_text("110.0\n")
        source["related_files"] = [
            {"source_path": str(tonic), "sha256": prep.file_hash(tonic)}
        ]
    return source, registry


def test_source_tonic_is_separate_and_paths_are_neutral(prep, tmp_path):
    source, registry = fake_source(prep, tmp_path, saraga=True)
    row = prep.make_record(source, registry, 220500, tmp_path / "output")
    assert row["provided_tonic"]["hz"] == 110 and row["estimated_tonic_hz"] is None
    assert row["provided_tonic"]["usage"] == "diagnostics_only"
    assert row["audio_path"] == "recordings/asset-a/audio.mp3"
    assert (tmp_path / "output" / row["audio_path"]).resolve() == Path(
        source["source_path"]
    )
    assert row["label_name"] == "A" and row["source_offset_seconds"] is None
    assert (
        row["principal_artist"] is None
        and row["artist_identity_status"] == "unresolved"
    )


def test_protection_crossings_are_rejected(prep):
    rows = [
        {
            "parent_group_id": "same",
            "source_parent_id": "p",
            "audio_sha256": "s",
            "role": x,
        }
        for x in ("fit", "selection")
    ]
    with pytest.raises(ValueError, match="protected roles"):
        prep.check_roles(rows)


def test_database_hides_query_truth_and_verifier_rejects_source_tamper(
    prep, tmp_path, settings
):
    source, registry = fake_source(prep, tmp_path)
    output = tmp_path / "published"
    row = prep.make_record(source, registry, 220500, output)
    chunks = prep.chunks_for(row["performance_id"], row["total_samples"], settings)
    prep.database(output / "registry.sqlite", [row], chunks, [])
    prep.write_rows(output / "performances.jsonl", [row])
    files = {
        str(p.relative_to(output)): prep.file_hash(p)
        for p in output.rglob("*")
        if p.is_file() and not p.is_symlink()
    }
    prep.save_json(output / "_dataset.json", {"files": files, "summary": {"assets": 1}})
    assert prep.verify(output) == {"assets": 1}
    with sqlite3.connect(output / "registry.sqlite") as db:
        columns = [x[1] for x in db.execute("PRAGMA table_info(query_metadata)")]
        assert "label_id" not in columns and "provided_hz" not in columns
        assert db.execute("SELECT COUNT(*) FROM fitting_references").fetchone()[0] == 1
        assert db.execute("SELECT tonic_hz FROM query_metadata").fetchone()[0] is None
    Path(source["source_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum changed"):
        prep.verify(output)


def test_unknown_phrase_flags_and_bad_rows_remain_review_items(prep, tmp_path):
    p = tmp_path / "example.mphrases-manual.txt"
    text = "0\t0\t1\tS R\nbroken\n9\t1\t2\tS\n"
    p.write_text(text)
    row = {
        "performance_id": "one",
        "role": "fit",
        "duration_seconds": 10,
        "sidecars": [
            {
                "kind": "phrase",
                "source_path": str(p),
                "path": "sidecars/phrase.txt",
                "sha256": prep.file_hash(p),
            }
        ],
    }
    entries, issues = prep.annotations([row])
    assert len(entries) == 1 and len(issues) == 3
    assert entries[0]["raw_flag"] == 0 and not entries[0]["usable_as_reviewed_target"]
    assert p.read_text() == text


def test_decode_receipts_resume_but_never_ignore_changed_audio(
    prep, tmp_path, monkeypatch
):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    row = {"source_path": str(audio), "file_checksum": prep.file_hash(audio)}
    calls = []
    monkeypatch.setattr(
        prep, "count_samples", lambda *args: calls.append(args) or 220500
    )
    a = prep.media_receipt(row, tmp_path / "receipts", "protocol")
    assert (
        prep.media_receipt(row, tmp_path / "receipts", "protocol") == a
        and len(calls) == 1
    )
    audio.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum changed"):
        prep.media_receipt(row, tmp_path / "receipts", "protocol")


def test_book_ingestion_cites_pages_and_is_idempotent(tmp_path, monkeypatch):
    book = module("ingest_books")
    source = tmp_path / "book.pdf"
    source.write_bytes(b"fixture PDF")
    monkeypatch.setattr(book, "extract_pages", lambda pdf: ["Yaman source passage", ""])
    folder = tmp_path / "knowledge"
    result = book.ingest(folder, source, "Example book", "example")
    assert (
        result["pages"] == 2
        and result["ocr_pages"] == 1
        and result["rules_created"] == 0
    )
    assert (
        book.ingest(folder, source, "Example book", "example")["status"]
        == "already_registered"
    )
    with sqlite3.connect(folder / "knowledge.sqlite") as db:
        row = db.execute(
            "SELECT source_id,page_number FROM corpus_fts WHERE corpus_fts MATCH ?",
            ("Yaman",),
        ).fetchone()
        assert row == ("example", 1)
        assert db.execute("SELECT COUNT(*) FROM raag_rules").fetchone()[0] == 0
        assert db.execute("SELECT license FROM sources").fetchone()[0] is None


def test_publication_is_resumable_and_preserves_previous_versions(prep, tmp_path):
    root = tmp_path / "dataset"
    root.mkdir()
    for version in ("one", "two"):
        p = root / "versions" / version
        p.mkdir(parents=True)
        (p / "_dataset.json").write_text("{}")
    prep.publish_aliases(root, "one")
    prep.publish_aliases(root, "one")
    assert (root / "current").resolve() == root / "versions/one"
    prep.publish_aliases(root, "two")
    assert (root / "current").resolve() == root / "versions/two"
    assert (root / "versions/one/_dataset.json").exists()
    (root / "registry.sqlite").unlink()
    (root / "registry.sqlite").write_bytes(b"user file")
    with pytest.raises(ValueError, match="conflicts"):
        prep.publish_aliases(root, "two")
    assert (root / "registry.sqlite").read_bytes() == b"user file"
