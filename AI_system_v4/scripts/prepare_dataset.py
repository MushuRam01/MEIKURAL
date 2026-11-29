"""Build an immutable V4 input dataset; never fit models or rewrite source files."""

import argparse
import bisect
import collections
import concurrent.futures
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

from meikural_v3.common import config, writer
from meikural_v3.data import Registry
from ragsense.audio.stream import count_samples, decoder_version
from ragsense.common import digest, file_hash, read_rows, save_json, write_rows
from ragsense.music.annotations import parse_interval


def relative_link(path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(os.path.relpath(target, path.parent))


def chunks_for(pid, total, settings):
    a, s = settings["audio"], settings["spectrogram"]
    rate = a["sample_rate"]
    window, stride, minimum = [
        round(a[key] * rate)
        for key in ("chunk_seconds", "stride_seconds", "min_valid_seconds")
    ]
    intervals = [
        (start, min(total, start + window))
        for start in range(0, total, stride)
        if min(window, total - start) >= minimum
    ]
    events = collections.Counter()
    for start, end in intervals:
        events[start] += 1
        events[end] -= 1
    points, prefix, covered = sorted(events), [0.0], 0
    for i, point in enumerate(points[:-1]):
        covered += events[point]
        prefix.append(
            prefix[-1] + (points[i + 1] - point) / covered if covered else prefix[-1]
        )
    rows = []
    for index, (start, end) in enumerate(intervals):
        valid = end - start
        rows.append(
            {
                "chunk_id": "chunk-" + digest([pid, start, settings]),
                "performance_id": pid,
                "chronological_index": index,
                "start_sample": start,
                "end_sample": end,
                "start_seconds": start / rate,
                "end_seconds": end / rate,
                "valid_seconds": valid / rate,
                "valid_samples": valid,
                "window_samples": window,
                "right_padding_samples": window - valid,
                "valid_sample_interval": [0, valid],
                "valid_stft_frame_interval": [
                    0,
                    min(
                        1 + window // s["hop_length"],
                        math.ceil(valid / s["hop_length"]),
                    ),
                ],
                "stft_shape": [
                    (s["max_cents_exclusive"] - s["min_cents"]) // s["step_cents"],
                    1 + window // s["hop_length"],
                ],
                "overlap_weight_seconds": (
                    prefix[bisect.bisect_left(points, end)]
                    - prefix[bisect.bisect_left(points, start)]
                )
                / rate,
                "preprocessing_id": digest(settings),
            }
        )
    return rows


def sidecar_kind(name):
    for suffix, kind in [
        (".ctonic.txt", "provided_tonic"),
        (".pitch.txt", "provided_pitch"),
        (".mphrases-manual.txt", "phrase"),
        (".sections-manual-p.txt", "section"),
        (".bpm-manual.txt", "bpm"),
        (".sama-manual.txt", "sama"),
        (".tempo-manual.txt", "tempo"),
        (".json", "source_metadata"),
    ]:
        if name.endswith(suffix):
            return kind
    return "source_sidecar"


def media_receipt(row, folder, protocol):
    source, checksum = Path(row["source_path"]), row["file_checksum"]
    signature = source.stat()
    if file_hash(source) != checksum:
        raise ValueError("Raw audio checksum changed: " + str(source))
    path = folder / (checksum + ".json")
    if path.exists():
        value = json.loads(path.read_text())
        if (
            value["checksum"] != checksum
            or value["protocol"] != protocol
            or value["samples"] <= 0
        ):
            raise ValueError("Invalid cached media receipt")
        return value
    samples = count_samples(source, 22050)
    current = source.stat()
    if samples <= 0 or (current.st_size, current.st_mtime_ns) != (
        signature.st_size,
        signature.st_mtime_ns,
    ):
        raise ValueError("Empty or changing decoded source")
    value = {
        "checksum": checksum,
        "protocol": protocol,
        "sample_rate": 22050,
        "samples": samples,
    }
    save_json(path, value)
    return value


def load_inputs(settings):
    registry = Registry(config(ROOT / settings["role_config"]))
    registry.assert_external_stable()
    view = ROOT / settings["source_view"]
    header = json.loads((view / "_dataset.json").read_text())
    if (
        file_hash(view / "manifest.jsonl") != header["manifest_sha256"]
        or file_hash(header["registry"]) != header["registry_sha256"]
    ):
        raise ValueError("Source view or original inventory changed")
    originals = {r["inventory_id"]: r for r in read_rows(header["registry"])}
    rows = read_rows(view / "manifest.jsonl")
    if set(originals) != {r["inventory_id"] for r in rows} or set(originals) != set(
        registry.catalog.records
    ):
        raise ValueError("Source view/stage inventory coverage disagrees")
    for row in rows:
        row["original"] = originals[row["inventory_id"]]
    if settings["include_handpicked_as_protected_external"]:
        for asset in registry.external["assets"]:
            rows.append(dict(asset, original=asset, related_files=[], external=True))
    inputs = {
        str(p.relative_to(ROOT)): file_hash(p)
        for p in [
            view / "_dataset.json",
            view / "manifest.jsonl",
            Path(header["registry"]),
            registry.catalog.output / "recordings.jsonl",
            registry.catalog.output / "chunks.jsonl",
            ROOT / settings["role_config"],
            ROOT / registry.cfg["source_inventory"],
            ROOT / registry.cfg["role_overlay"],
            ROOT / registry.external_cfg["output_root"] / "protection.json",
        ]
    }
    return registry, rows, inputs


def make_record(source, registry, samples, staging):
    pid = source["inventory_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", pid):
        raise ValueError("Unsafe inventory ID")
    original = source["original"]
    external = source.get("external", False)
    stage = registry.catalog.records.get(pid, {})
    active = registry.by_id.get(pid)
    label = stage.get("final_label")
    if external:
        label = {
            "concept_id": source["truth"],
            "name_canonical": source["truth_name"],
            "source": source["label_source"],
        }
    role = (
        active["role"]
        if active
        else "external_development"
        if external
        else "unlabelled"
        if label is None
        else "quarantine"
        if not registry.catalog.allowed(stage)
        else "sealed_" + stage["combined_split"]
        if stage["combined_split"]
        in ("test", "external_test", "ood_test", "ood_validation_test_reserved")
        else "quarantine"
    )
    source_path = Path(source["source_path"])
    audio = Path("recordings") / pid / ("audio" + source_path.suffix.lower())
    relative_link(staging / audio, source_path)
    sidecars, provided = [], None
    for item in source["related_files"]:
        path = Path(item["source_path"])
        if path.suffix.lower() in (
            ".mp3",
            ".wav",
            ".flac",
            ".m4a",
            ".ogg",
            ".opus",
            ".aac",
            ".aiff",
        ):
            continue
        if path.is_symlink() or not path.is_file() or file_hash(path) != item["sha256"]:
            raise ValueError("Changed source sidecar: " + str(path))
        dest = Path("recordings") / pid / "sidecars" / path.name
        relative_link(staging / dest, path)
        kind = sidecar_kind(path.name)
        sidecars.append(
            {
                "kind": kind,
                "path": dest.as_posix(),
                "source_path": str(path),
                "sha256": item["sha256"],
            }
        )
        if kind == "provided_tonic":
            if provided is not None:
                raise ValueError("Ambiguous tonic sidecars")
            hz = float(path.read_text().strip())
            if not math.isfinite(hz) or hz <= 0:
                raise ValueError("Invalid supplied tonic")
            provided = {
                "hz": hz,
                "source": dest.as_posix(),
                "source_sha256": item["sha256"],
                "method": "source_derived_ctonic",
                "usage": "diagnostics_only",
                "reviewed": False,
            }
    if provided is None and type(original.get("annotations", {}).get("tonic_hz")) in (
        int,
        float,
    ):
        hz = original["annotations"]["tonic_hz"]
        if math.isfinite(hz) and hz > 0:
            provided = {
                "hz": hz,
                "source": "source_metadata/" + pid + ".json",
                "method": "source_metadata_tonic",
                "usage": "diagnostics_only",
                "reviewed": False,
            }
    artists = stage.get("all_artists", original.get("all_artists", []))
    principal = stage.get("principal_artist")
    fingerprint = original.get("audio_fingerprint")
    if fingerprint:
        path = Path(fingerprint["path"])
        if not path.is_file() or file_hash(path) != fingerprint["sha256"]:
            raise ValueError("Existing fingerprint changed or missing: " + str(path))
        target = Path("source_indexes/fingerprints") / (pid + ".raw")
        relative_link(staging / target, path)
        fingerprint = dict(fingerprint, path=target.as_posix(), source_path=str(path))
    row = {
        "performance_id": pid,
        "audio_path": audio.as_posix(),
        "audio_sha256": source["file_checksum"],
        "source_dataset": original.get("source_dataset", "handpicked_external"),
        "source_path": str(source_path),
        "source_parent_id": stage.get(
            "parent_recording_id", original.get("parent_recording_id", pid)
        ),
        "parent_group_id": active["evidence_group"]
        if active
        else stage.get("leakage_group", source.get("evidence_group", pid)),
        "split_group_id": stage.get("split_group"),
        "role": role,
        "source_split": original.get("source_split"),
        "source_experiment_split": stage.get("combined_split"),
        "label_id": label["concept_id"] if label else None,
        "label_name": label["name_canonical"] if label else None,
        "label_provenance": label,
        "mbid": stage.get("mbid", original.get("mbid")),
        "title": original.get("performance_title"),
        "original_labels": original.get("raag_labels", []),
        "principal_artist": principal,
        "artists": artists,
        "artist_ids": sorted(
            {a["mbid"] for a in artists + [principal or {}] if a.get("mbid")}
        ),
        "artist_identity_status": "unresolved" if not principal else "source_metadata",
        "license": original.get("license"),
        "rights_metadata": {
            k: original.get(k)
            for k in ("license_source", "curated_license", "raw_audio_rights")
        },
        "sample_rate": 22050,
        "total_samples": samples,
        "duration_seconds": samples / 22050,
        "is_excerpt": bool(original.get("source_video_id")),
        "source_video_id": original.get("source_video_id"),
        "source_offset_seconds": original.get("source_offset_s"),
        "continuous_parent_available": original.get("source_dataset")
        == "saraga_hindustani_1.5"
        or external,
        "provided_tonic": provided,
        "estimated_tonic_hz": None,
        "estimated_tonic_status": "pending_audio_only_v4_preprocessing",
        "sidecars": sidecars,
        "eligible_for_fitting": role == "fit"
        and label is not None
        and samples >= 5 * 22050,
        "eligible_for_reference_index": role == "fit"
        and label is not None
        and samples >= 5 * 22050,
        "protected": role not in ("fit", "unlabelled"),
        "source_fingerprint": fingerprint,
        "evaluation_scope": stage.get("combined_evaluation_scope"),
        "grouping_policy": stage.get("grouping_policy"),
    }
    save_json(
        staging / "source_metadata" / (pid + ".json"),
        {"original": original, "stage": stage, "active_role": active},
    )
    return row


def check_roles(rows):
    by = collections.defaultdict(set)
    for r in rows:
        for group in ("parent_group_id", "source_parent_id", "audio_sha256"):
            by[(group, r[group])].add(r["role"])
    conflicts = [k for k, v in by.items() if "fit" in v and len(v) > 1]
    if conflicts:
        raise ValueError(
            "Fitting component crosses protected roles: " + str(conflicts[:5])
        )


def annotations(rows):
    entries, issues = [], []
    for row in rows:
        for file in row["sidecars"]:
            if file["kind"] not in ("section", "phrase"):
                continue
            for number, text in enumerate(
                Path(file["source_path"]).read_text().splitlines(), 1
            ):
                if not text.strip():
                    continue
                item = {
                    "performance_id": row["performance_id"],
                    "role": row["role"],
                    "source": file["path"],
                    "source_sha256": file["sha256"],
                    "line": number,
                    "raw_text": text,
                    "kind": file["kind"],
                    "review_status": "source_unreviewed",
                    "usable_as_reviewed_target": False,
                }
                try:
                    start, flag, duration, label = parse_interval(
                        text, "\t" if file["kind"] == "phrase" else ","
                    )
                    if start + duration > row["duration_seconds"] + 0.05:
                        raise ValueError("Annotation exceeds decoded duration")
                    item.update(
                        annotation_id="annotation-"
                        + digest([row["performance_id"], file["sha256"], number]),
                        start_seconds=start,
                        end_seconds=start + duration,
                        raw_flag=flag,
                        label=label,
                    )
                    entries.append(item)
                    if file["kind"] == "phrase" and flag not in (1, 2):
                        issues.append(
                            dict(
                                item,
                                reason="Unknown source phrase flag preserved without musical interpretation",
                            )
                        )
                except (ValueError, StopIteration) as error:
                    issues.append(dict(item, reason=str(error)))
    return entries, issues


def database(path, rows, chunks, entries):
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE performances (performance_id TEXT PRIMARY KEY, parent_group_id TEXT NOT NULL, source_parent_id TEXT NOT NULL,
          audio_path TEXT NOT NULL, audio_sha256 TEXT NOT NULL, duration_seconds REAL NOT NULL, total_samples INTEGER NOT NULL,
          role TEXT NOT NULL, label_id TEXT, label_name TEXT, eligible_for_fitting INTEGER NOT NULL, eligible_for_reference_index INTEGER NOT NULL, metadata_json TEXT NOT NULL);
        CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, performance_id TEXT NOT NULL REFERENCES performances, chronological_index INTEGER NOT NULL, start_sample INTEGER NOT NULL, valid_samples INTEGER NOT NULL, right_padding_samples INTEGER NOT NULL, metadata_json TEXT NOT NULL);
        CREATE TABLE tonics (performance_id TEXT PRIMARY KEY REFERENCES performances, provided_hz REAL, estimated_hz REAL, provenance_json TEXT NOT NULL);
        CREATE TABLE sidecars (performance_id TEXT NOT NULL REFERENCES performances, kind TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL);
        CREATE TABLE annotations (annotation_id TEXT PRIMARY KEY, performance_id TEXT NOT NULL REFERENCES performances, kind TEXT NOT NULL, start_seconds REAL NOT NULL, end_seconds REAL NOT NULL, review_status TEXT NOT NULL, metadata_json TEXT NOT NULL);
        CREATE INDEX chunks_by_performance ON chunks(performance_id, chronological_index);
        CREATE INDEX performances_by_role ON performances(role);
        CREATE VIEW fitting_references AS SELECT * FROM performances WHERE eligible_for_fitting=1 AND eligible_for_reference_index=1;
        CREATE VIEW query_metadata AS SELECT p.performance_id,p.audio_path,p.duration_seconds,p.total_samples,t.estimated_hz AS tonic_hz FROM performances p JOIN tonics t USING(performance_id);
        """)
        for row in rows:
            db.execute(
                "INSERT INTO performances VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    row[k]
                    for k in (
                        "performance_id",
                        "parent_group_id",
                        "source_parent_id",
                        "audio_path",
                        "audio_sha256",
                        "duration_seconds",
                        "total_samples",
                        "role",
                        "label_id",
                        "label_name",
                        "eligible_for_fitting",
                        "eligible_for_reference_index",
                    )
                ]
                + [json.dumps(row)],
            )
            db.execute(
                "INSERT INTO tonics VALUES(?,?,?,?)",
                (
                    row["performance_id"],
                    (row["provided_tonic"] or {}).get("hz"),
                    None,
                    json.dumps(row["provided_tonic"]),
                ),
            )
            db.executemany(
                "INSERT INTO sidecars VALUES(?,?,?,?)",
                [
                    (row["performance_id"], f["kind"], f["path"], f["sha256"])
                    for f in row["sidecars"]
                ],
            )
        db.executemany(
            "INSERT INTO chunks VALUES(?,?,?,?,?,?,?)",
            [
                (
                    r["chunk_id"],
                    r["performance_id"],
                    r["chronological_index"],
                    r["start_sample"],
                    r["valid_samples"],
                    r["right_padding_samples"],
                    json.dumps(r),
                )
                for r in chunks
            ],
        )
        db.executemany(
            "INSERT INTO annotations VALUES(?,?,?,?,?,?,?)",
            [
                (
                    r["annotation_id"],
                    r["performance_id"],
                    r["kind"],
                    r["start_seconds"],
                    r["end_seconds"],
                    r["review_status"],
                    json.dumps(r),
                )
                for r in entries
            ],
        )
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def verify(folder, source_hashes=True):
    manifest = json.loads((folder / "_dataset.json").read_text())
    for name, sha in manifest["files"].items():
        if file_hash(folder / name) != sha:
            raise ValueError("Generated dataset file changed: " + name)
    rows = read_rows(folder / "performances.jsonl")
    check_roles(rows)
    for row in rows:
        checks = [
            (folder / row["audio_path"], row["source_path"], row["audio_sha256"])
        ] + [
            (folder / f["path"], f["source_path"], f["sha256"]) for f in row["sidecars"]
        ]
        if row.get("source_fingerprint"):
            f = row["source_fingerprint"]
            checks.append((folder / f["path"], f["source_path"], f["sha256"]))
        for link, original, sha in checks:
            if (
                not link.is_symlink()
                or os.path.isabs(os.readlink(link))
                or link.resolve() != Path(original).resolve()
            ):
                raise ValueError("Broken or altered V4 source link: " + str(link))
            if source_hashes and file_hash(link) != sha:
                raise ValueError("Linked source checksum changed: " + str(link))
    with sqlite3.connect(f"file:{folder / 'registry.sqlite'}?mode=ro", uri=True) as db:
        if (
            db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or db.execute("PRAGMA foreign_key_check").fetchall()
        ):
            raise ValueError("Registry database integrity failure")
    return manifest["summary"]


def publish_aliases(destination, version):
    settings = {"version": version}
    for name, target in {
        "current": "versions/" + settings["version"],
        "recordings": "current/recordings",
        "registry.sqlite": "current/registry.sqlite",
        "manifest.jsonl": "current/performances.jsonl",
        "chunks.jsonl": "current/chunks.jsonl",
        "annotations.jsonl": "current/annotations.jsonl",
        "labels.json": "current/labels.json",
        "source_metadata": "current/source_metadata",
        "source_indexes": "current/source_indexes",
        "review.jsonl": "current/review.jsonl",
        "splits": "current/splits",
        "query_manifest.jsonl": "current/query_manifest.jsonl",
        "preprocessing.json": "current/preprocessing.json",
        "_dataset.json": "current/_dataset.json",
    }.items():
        link = destination / name
        if link.is_symlink() and os.readlink(link) == target:
            continue
        if link.exists() or link.is_symlink():
            if (
                name != "current"
                or not link.is_symlink()
                or not link.resolve().is_relative_to(destination / "versions")
                or not (link / "_dataset.json").is_file()
            ):
                raise ValueError("Existing V4 alias conflicts: " + str(link))
            temporary = destination / ".current_next"
            if temporary.is_symlink():
                temporary.unlink()
            if temporary.exists():
                raise ValueError("Unexpected alias staging file")
            temporary.symlink_to(target)
            os.replace(temporary, link)
        else:
            link.symlink_to(target)


def build(settings, workers=2):
    destination = ROOT / settings["destination"]
    if destination.is_symlink() or not destination.resolve().is_relative_to(
        (ROOT / "data").resolve()
    ):
        raise ValueError("V4 destination must be a real directory under data")
    destination.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", settings["version"]):
        raise ValueError("Invalid dataset version")
    registry, sources, inputs = load_inputs(settings)
    protocol = digest(
        {
            "decoder": decoder_version(),
            "source": file_hash(ROOT / "AI_system/src/ragsense/audio/stream.py"),
            "sample_rate": 22050,
        }
    )
    identity = digest(
        {
            "inputs": inputs,
            "settings": settings,
            "builder": file_hash(__file__),
            "decode_protocol": protocol,
        }
    )
    final = destination / "versions" / settings["version"]
    if final.exists():
        if json.loads((final / "_dataset.json").read_text())["identity"] != identity:
            raise ValueError("Existing V4 dataset differs; use a new version")
        result = verify(final)
        publish_aliases(destination, settings["version"])
        return result
    receipts = destination / "_work" / protocol
    receipts.mkdir(parents=True, exist_ok=True)
    completed, failures = {}, []
    with writer(destination / ".prepare.lock"):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {
                pool.submit(media_receipt, row, receipts, protocol): row
                for row in sources
            }
            for i, future in enumerate(concurrent.futures.as_completed(tasks), 1):
                row = tasks[future]
                try:
                    completed[row["inventory_id"]] = future.result()
                except (
                    ValueError,
                    RuntimeError,
                    OSError,
                    subprocess.SubprocessError,
                ) as error:
                    failures.append(
                        {"performance_id": row["inventory_id"], "error": str(error)}
                    )
                if i % 25 == 0 or i == len(sources):
                    print(
                        f"Media validation {i}/{len(sources)}; failures={len(failures)}",
                        flush=True,
                    )
        save_json(
            destination / "preparation_status.json",
            {
                "identity": identity,
                "assets": len(sources),
                "completed": len(completed),
                "failures": failures,
            },
        )
        if failures:
            raise ValueError(
                "Media validation failed; see preparation_status.json. Receipts are resumable."
            )
        final.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".building_", dir=final.parent
        ) as temporary:
            staging = Path(temporary)
            rows = [
                make_record(
                    row, registry, completed[row["inventory_id"]]["samples"], staging
                )
                for row in sources
            ]
            check_roles(rows)
            chunks = []
            for row in rows:
                for chunk in chunks_for(
                    row["performance_id"], row["total_samples"], settings
                ):
                    chunk.update(
                        role=row["role"],
                        eligible_for_fitting=row["eligible_for_fitting"],
                        label_id=row["label_id"],
                    )
                    chunks.append(chunk)
            entries, issues = annotations(rows)
            write_rows(staging / "performances.jsonl", rows)
            write_rows(staging / "chunks.jsonl", chunks)
            write_rows(staging / "annotations.jsonl", entries)
            write_rows(staging / "review.jsonl", issues)
            for role in sorted({r["role"] for r in rows}):
                write_rows(
                    staging / "splits" / (role + ".jsonl"),
                    [r for r in rows if r["role"] == role],
                )
            write_rows(
                staging / "query_manifest.jsonl",
                [
                    {
                        k: r[k]
                        for k in (
                            "performance_id",
                            "audio_path",
                            "duration_seconds",
                            "total_samples",
                            "estimated_tonic_hz",
                        )
                    }
                    for r in rows
                ],
            )
            save_json(staging / "preprocessing.json", settings)
            labels = []
            for label in sorted({r["label_id"] for r in rows if r["label_id"]}):
                members = [r for r in rows if r["label_id"] == label]
                fitting = [r for r in members if r["eligible_for_fitting"]]
                labels.append(
                    {
                        "concept_id": label,
                        "name": members[0]["label_name"],
                        "assets": len(members),
                        "fitting_assets": len(fitting),
                        "fitting_parent_groups": len(
                            {r["parent_group_id"] for r in fitting}
                        ),
                        "verified_musically": False,
                    }
                )
            save_json(staging / "labels.json", labels)
            database(staging / "registry.sqlite", rows, chunks, entries)
            summary = {
                "assets": len(rows),
                "corpus_assets": sum(r["role"] != "external_development" for r in rows),
                "protected_external": sum(
                    r["role"] == "external_development" for r in rows
                ),
                "source_counts": dict(
                    collections.Counter(r["source_dataset"] for r in rows)
                ),
                "roles": dict(collections.Counter(r["role"] for r in rows)),
                "fitting_assets": sum(r["eligible_for_fitting"] for r in rows),
                "fitting_concepts": len(
                    {r["label_id"] for r in rows if r["eligible_for_fitting"]}
                ),
                "fitting_parents": len(
                    {r["parent_group_id"] for r in rows if r["eligible_for_fitting"]}
                ),
                "provided_tonics": sum(r["provided_tonic"] is not None for r in rows),
                "sidecars": dict(
                    collections.Counter(f["kind"] for r in rows for f in r["sidecars"])
                ),
                "chunks": len(chunks),
                "annotations": len(entries),
                "annotation_review_items": len(issues),
                "sample_rate": 22050,
                "technical_audio_decode": "complete",
                "cnn_feature_arrays": "not_generated",
                "audio_estimated_v4_tonics": "not_generated",
                "knowledge_pdfs": "awaiting_user",
            }
            files = {
                str(p.relative_to(staging)): file_hash(p)
                for p in staging.rglob("*")
                if p.is_file() and not p.is_symlink()
            }
            save_json(
                staging / "_dataset.json",
                {
                    "version": settings["version"],
                    "identity": identity,
                    "input_hashes": inputs,
                    "decode_protocol": protocol,
                    "files": files,
                    "summary": summary,
                },
            )
            # Temporary and final directories have equal depth, so relative source links survive publication.
            verify(staging, source_hashes=True)
            staging.rename(final)
        publish_aliases(destination, settings["version"])
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "AI_system_v4/configs/dataset.json")
    )
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text())
    if settings["audio"]["sample_rate"] != 22050:
        raise ValueError("This protocol requires22050Hz")
    if (
        settings["audio"]["chunk_seconds"],
        settings["audio"]["stride_seconds"],
        settings["audio"]["min_valid_seconds"],
        settings["audio"]["first_start_seconds"],
    ) != (30, 15, 5, 0):
        raise ValueError("Use the pinned zero-start30s/15s/5s V4 input protocol")
    result = (
        verify((ROOT / settings["destination"] / "current").resolve())
        if args.verify
        else build(settings, args.workers)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
