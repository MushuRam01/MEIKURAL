"""Read-only, training-only source annotations with an explicit review queue."""

import csv
import math
from pathlib import Path

from ragsense.common import ROOT, digest, file_hash, save_json, write_rows
from ragsense.features.catalog import Catalog, load_settings


def parse_interval(line, delimiter="\t"):
    cells = next(csv.reader([line], delimiter=delimiter))
    if len(cells) < 4:
        raise ValueError("Expected start, flag/index, duration, label")
    start, flag, duration = float(cells[0]), float(cells[1]), float(cells[2])
    label = delimiter.join(cells[3:]).strip()
    if (
        not math.isfinite(start + flag + duration)
        or start < 0
        or duration <= 0
        or not label
    ):
        raise ValueError("Invalid interval or empty label")
    return start, flag, duration, label


def import_annotations(cfg):
    catalog = Catalog(load_settings(ROOT / cfg["retrieval_config"]))
    rows = []
    review = []
    duration = {}
    for c in catalog.chunks:
        duration[c["inventory_id"]] = max(
            duration.get(c["inventory_id"], 0), c["end_s"]
        )
    for r in catalog.records.values():
        if (
            not r["combined_fit_eligible"]
            or not catalog.allowed(r)
            or r["source_dataset"] != "saraga_hindustani_1.5"
        ):
            continue
        if r["data_role"] == "evaluation_only":
            raise ValueError("Protected annotation import forbidden")
        for suffix, delimiter in [
            ("mphrases-manual.txt", "\t"),
            ("sections-manual-p.txt", ","),
        ]:
            for path in sorted(Path(r["source_path"]).parent.glob("*." + suffix)):
                checksum = file_hash(path)
                for number, line in enumerate(path.read_text().splitlines(), 1):
                    if not line.strip():
                        continue
                    source = {
                        "inventory_id": r["inventory_id"],
                        "source_path": str(path),
                        "source_sha256": checksum,
                        "line": number,
                        "raw_text": line,
                    }
                    try:
                        start, flag, length, label = parse_interval(line, delimiter)
                        if start + length > duration[r["inventory_id"]] + 0.05:
                            raise ValueError(
                                "Annotation extends beyond decoded audio; review required"
                            )
                        phrase = suffix.startswith("mphrases")
                        entry = dict(
                            source,
                            id=digest([r["file_checksum"], checksum, number]),
                            kind="phrase" if phrase else "section",
                            start_s=start,
                            end_s=start + length,
                            raw_flag=flag,
                            label=label,
                            concept_id=r["final_label"]["concept_id"],
                            concept_name=r["final_label"]["name_canonical"],
                            evidence_group=r["leakage_group"],
                            audio_path=r["source_path"],
                            file_checksum=r["file_checksum"],
                            annotation_status="source_manual"
                            if not phrase or flag in (1, 2)
                            else "flag_review_required",
                            scope="raag_representative_source_claim"
                            if phrase and flag == 2
                            else "recording_representative_source_claim"
                            if phrase and flag == 1
                            else "uninterpreted_source_flag"
                            if phrase
                            else "structural_section",
                        )
                        rows.append(entry)
                        if entry["annotation_status"] == "flag_review_required":
                            review.append(
                                dict(
                                    source,
                                    reason="Undocumented flag preserved; no musical meaning assigned",
                                    raw_flag=flag,
                                )
                            )
                    except ValueError as e:
                        review.append(dict(source, reason=str(e)))
    base = ROOT / cfg["output_root"] / "annotations"
    base.mkdir(parents=True, exist_ok=True)
    write_rows(base / "entries.jsonl", rows)
    write_rows(base / "review.jsonl", review)
    result = {
        "entries": len(rows),
        "phrases": sum(r["kind"] == "phrase" for r in rows),
        "eligible_source_phrases": sum(
            r["kind"] == "phrase" and r["annotation_status"] == "source_manual"
            for r in rows
        ),
        "review_items": len(review),
        "entries_sha256": file_hash(base / "entries.jsonl"),
        "stage_recordings_sha256": catalog.report["recordings_sha256"],
        "protection": catalog.settings.get("protection"),
        "source": "manual annotations only; no derived pitch/tonic imported as truth",
    }
    save_json(base / "manifest.json", result)
    return result
