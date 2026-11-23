"""Read-only corpus audit. Run with root .venv/bin/python3 from any directory."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(command, timeout=600):
    return subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False
    )


def near_error(a, b, maximum_offset, minimum_frames):
    """Candidate screen only; fixed-step offset scan, not proof of non-duplication."""
    best = 1.0
    for offset in range(-maximum_offset, maximum_offset + 1, 4):
        x, y = (a[offset:], b) if offset >= 0 else (a, b[-offset:])
        n = min(len(x), len(y))
        if n < minimum_frames:
            continue
        # Bounded, evenly spaced samples over the overlapping fingerprint.
        idx = np.linspace(0, n - 1, min(n, 1500), dtype=int)
        bits = np.bitwise_xor(x[idx], y[idx]).view(np.uint8)
        best = min(best, float(np.unpackbits(bits).mean()))
    return best


def inspect_audio(path, source, out, cfg):
    relative = path.relative_to(source).as_posix()
    row = {
        "relative_path": relative,
        "source_path": str(path),
        "source_dataset": "saraga_hindustani_1.5",
        "file_checksum": checksum(path),
        "bytes": path.stat().st_size,
        "split": "unassigned",
        "data_role": "unassigned",
        "license": None,
        "license_source": None,
        "notes": [],
        "raag_labels": [],
        "lead_artists": [],
        "all_artists": [],
        "album_artists": [],
        "vocal_artists": [],
        "annotations": {},
        "manifest_version": "inventory-1.0",
        "decode_ok": False,
    }
    metadata = sorted(path.parent.glob("*.json"))
    row["metadata_path"] = (
        str(metadata[0].relative_to(source)) if len(metadata) == 1 else None
    )
    if len(metadata) != 1:
        row["notes"].append(f"metadata_file_count:{len(metadata)}")
    else:
        try:
            m = json.loads(metadata[0].read_text())
            row.update(
                mbid=m.get("mbid"),
                performance_title=m.get("title"),
                metadata_length_ms=m.get("length"),
            )
            row["album_artists"] = m.get("album_artists", [])
            row["raag_labels"] = [
                {
                    "name_raw": r.get("common_name"),
                    "name_canonical": r.get("common_name"),
                    "uuid": r.get("uuid"),
                    "transliterated_name": r.get("name"),
                    "confidence": None,
                    "source": row["metadata_path"],
                    "scope": "recording_metadata_not_verified_interval",
                }
                for r in m.get("raags", [])
            ]
            for a in m.get("artists", []):
                artist = {
                    "name": a.get("artist", {}).get("name"),
                    "mbid": a.get("artist", {}).get("mbid"),
                    "instrument": a.get("instrument", {}).get("name"),
                    "lead": a.get("lead"),
                }
                row["all_artists"].append(artist)
                if a.get("lead") is True:
                    row["lead_artists"].append(artist)
                if artist["instrument"] == "Voice":
                    row["vocal_artists"].append(artist)
        except (ValueError, TypeError, AttributeError) as e:
            row["notes"].append("invalid_metadata:" + str(e))
    row["annotations"] = {
        p.name: {"bytes": p.stat().st_size} for p in sorted(path.parent.glob("*.txt"))
    }
    identity = (row.get("mbid") or relative) + ":" + row["file_checksum"]
    row["inventory_id"] = "saraga-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    # This is an immutable inventory/asset ID, not the future canonical performance ID.
    if not row["raag_labels"]:
        row["notes"].append("missing_raag_label")
    if not row["lead_artists"]:
        row["notes"].append("missing_lead_artist")
    if any(not a.get("mbid") for a in row["all_artists"]):
        row["notes"].append("missing_artist_mbid")
    return inspect_media(path, out, cfg, row)


def inspect_media(path, out, cfg, row):
    """Shared bounded full-decode media audit, independent of source metadata."""
    probe = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    if probe.returncode:
        row["notes"].append("probe_failed:" + probe.stderr.strip())
        return row
    info = json.loads(probe.stdout)
    streams = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    if not streams:
        row["notes"].append("no_audio_stream")
        return row
    s = streams[0]
    row.update(
        duration_seconds=float(info["format"].get("duration", s.get("duration", 0))),
        sample_rate_original=int(s["sample_rate"]),
        channels_original=int(s["channels"]),
        codec=s.get("codec_name"),
        format_name=info["format"].get("format_name"),
    )
    if row["duration_seconds"] < cfg["short_recording_seconds"]:
        row["notes"].append("short_recording")
    if row.get("metadata_length_ms") is not None:
        row["duration_difference_seconds"] = (
            row["duration_seconds"] - row["metadata_length_ms"] / 1000
        )
        if (
            abs(row["duration_difference_seconds"])
            > cfg["metadata_duration_tolerance_seconds"]
        ):
            row["notes"].append("metadata_duration_disagreement")
    fingerprint = out / "fingerprints" / (row["inventory_id"] + ".raw")
    # Decode the entire recording once; fingerprint and canonical PCM digest share that decode.
    with tempfile.TemporaryDirectory(dir=out) as work:
        temporary = Path(work) / "fingerprint.raw"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "warning",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
        ]
        for target in ("hash", "chromaprint"):
            command += [
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(cfg["fingerprint_sample_rate"]),
                "-threads",
                "1",
            ]
            command += (
                ["-f", "hash", "-hash", "sha256", "-"]
                if target == "hash"
                else ["-f", "chromaprint", "-fp_format", "raw", str(temporary)]
            )
        try:
            result = run(command, cfg["decode_timeout_seconds"])
            row["decode_ok"] = result.returncode == 0
            row["decoder_messages"] = result.stderr.strip()
            if row["decode_ok"]:
                row["decoded_pcm_sha256"] = result.stdout.strip().removeprefix(
                    "SHA256="
                )
                temporary.replace(fingerprint)
                row["audio_fingerprint"] = {
                    "algorithm": "ffmpeg_chromaprint_algorithm_1_raw",
                    "path": str(fingerprint),
                    "sha256": checksum(fingerprint),
                    "frames": fingerprint.stat().st_size // 4,
                }
            else:
                row["notes"].append("full_decode_failed")
        except subprocess.TimeoutExpired:
            row["notes"].append("full_decode_timeout")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "AI_system/configs/audit.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    source = (ROOT / cfg["dataset_root"]).resolve()
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "COMPLETE").unlink(missing_ok=True)
    (out / "fingerprints").mkdir(exist_ok=True)
    files = sorted(p for p in source.rglob("*") if p.is_file())
    audio = [p for p in files if p.suffix.lower() in cfg["audio_extensions"]]
    if not audio:
        raise ValueError(f"No audio found in {source}")
    before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    rows = []
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        for i, row in enumerate(
            pool.map(lambda p: inspect_audio(p, source, out, cfg), audio), 1
        ):
            rows.append(row)
            print(
                f"{i}/{len(audio)} decode={row['decode_ok']} {row['relative_path']}",
                flush=True,
            )
    groups = []
    for key in ["mbid", "file_checksum", "decoded_pcm_sha256"]:
        by = defaultdict(list)
        for r in rows:
            if r.get(key):
                by[r[key]].append(r["inventory_id"])
        groups += [
            {"method": key, "value": k, "members": v}
            for k, v in by.items()
            if len(v) > 1
        ]
    candidates = []
    for i, a in enumerate(rows):
        if not a.get("audio_fingerprint"):
            continue
        x = np.fromfile(ROOT / a["audio_fingerprint"]["path"], dtype="<u4")
        for b in rows[i + 1 :]:
            if not b.get("audio_fingerprint"):
                continue
            ratio = min(a["duration_seconds"], b["duration_seconds"]) / max(
                a["duration_seconds"], b["duration_seconds"]
            )
            if ratio < cfg["near_duplicate_duration_ratio"]:
                continue
            y = np.fromfile(ROOT / b["audio_fingerprint"]["path"], dtype="<u4")
            error = near_error(
                x,
                y,
                cfg["near_duplicate_max_offset_frames"],
                cfg["minimum_fingerprint_frames"],
            )
            if error <= cfg["near_duplicate_max_bit_error"]:
                candidates.append(
                    {
                        "a": a["inventory_id"],
                        "b": b["inventory_id"],
                        "bit_error": error,
                        "status": "review_required_not_automatic_merge",
                    }
                )
    parent = {r["inventory_id"]: r["inventory_id"] for r in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for group in groups:
        for member in group["members"][1:]:
            a, b = find(group["members"][0]), find(member)
            parent[max(a, b)] = min(a, b)
    for r in rows:
        r["duplicate_group"] = find(r["inventory_id"])
    after = {
        str(p): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in source.rglob("*")
        if p.is_file()
    }
    if before != after:
        raise RuntimeError("Raw source file inventory changed during audit")

    def write_json(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    text = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
    )
    (out / "recordings.jsonl").write_text(text)
    frame = pd.DataFrame(rows)
    # Nested fields use JSON text in portable CSV/Parquet preview columns.
    for col in frame:
        if any(isinstance(x, (dict, list)) for x in frame[col]):
            frame[col] = frame[col].map(lambda x: json.dumps(x, ensure_ascii=False))
    frame.to_csv(out / "recordings.csv", index=False)
    frame.to_parquet(out / "recordings.parquet", index=False)
    write_json(
        "duplicates.json",
        {
            "exact_groups": groups,
            "near_duplicate_candidates": candidates,
            "limitation": "Heuristic similar-duration, limited-offset Chromaprint screen; does not rule out excerpts, large offsets, time stretch, or missed duplicates.",
        },
    )
    raags = defaultdict(
        lambda: {
            "recordings": 0,
            "duration_seconds": 0,
            "artists": set(),
            "uuids": set(),
        }
    )
    artists = defaultdict(
        lambda: {"recordings": 0, "duration_seconds": 0, "raags": set()}
    )
    for r in rows:
        for label in r["raag_labels"]:
            v = raags[label["name_canonical"]]
            v["recordings"] += 1
            v["duration_seconds"] += r.get("duration_seconds", 0)
            v["artists"].update(a["name"] for a in r["lead_artists"])
            v["uuids"].add(label["uuid"])
        for a in r["lead_artists"]:
            v = artists[a["name"]]
            v["recordings"] += 1
            v["duration_seconds"] += r.get("duration_seconds", 0)
            v["raags"].update(x["name_canonical"] for x in r["raag_labels"])
    for values in (raags, artists):
        for v in values.values():
            for k in v:
                if isinstance(v[k], set):
                    v[k] = sorted(v[k])
    summary = {
        "schema_version": "inventory-1.0",
        "source": str(source),
        "recordings": len(rows),
        "source_files": len(files),
        "extensions": dict(Counter(p.suffix or "<none>" for p in files)),
        "audio_bytes": sum(r["bytes"] for r in rows),
        "duration_hours": sum(r.get("duration_seconds", 0) for r in rows) / 3600,
        "decoded_ok": sum(r["decode_ok"] for r in rows),
        "labelled": sum(bool(r["raag_labels"]) for r in rows),
        "unlabelled": sum(not r["raag_labels"] for r in rows),
        "multilabel": sum(len(r["raag_labels"]) > 1 for r in rows),
        "sample_rates": dict(Counter(r.get("sample_rate_original") for r in rows)),
        "channels": dict(Counter(r.get("channels_original") for r in rows)),
        "notes": dict(Counter(n.split(":")[0] for r in rows for n in r["notes"])),
        "raags": dict(sorted(raags.items())),
        "artists": dict(sorted(artists.items())),
        "orphan_metadata": [
            str(p.relative_to(source))
            for p in files
            if p.suffix == ".json" and p.parent not in {a.parent for a in audio}
        ],
        "raw_size_mtime_unchanged": True,
        "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "config": cfg,
        "ffmpeg_version": run(["ffmpeg", "-version"]).stdout.splitlines()[0],
    }
    write_json("summary.json", summary)
    write_json(
        "review_queue.json",
        [
            {
                "inventory_id": r["inventory_id"],
                "path": r["relative_path"],
                "issues": r["notes"],
            }
            for r in rows
            if r["notes"]
        ],
    )
    write_json("resolved_config.json", cfg)
    (out / "COMPLETE").write_text(summary["manifest_sha256"] + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in {"raags", "artists", "config"}
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
