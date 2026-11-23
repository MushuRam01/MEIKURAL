"""Download once, audit HF clips, and build a provenance-preserving two-source registry."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from audit_saraga import ROOT, checksum, inspect_media
from huggingface_hub import snapshot_download


def parse_clip_name(name):
    match = re.fullmatch(
        r"([^/]+)/(train|test)_\[([A-Za-z0-9_-]{11})\]_chunk(\d+)\.mp3", name
    )
    if not match:
        raise ValueError(f"Unexpected source filename: {name}")
    label, split, video, chunk = match.groups()
    return label, split, video, int(chunk)


def normalized_name(name):
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def find_subclip(query, references, inverted, cfg):
    """Anchor-vote candidate generation then whole-overlap Hamming verification."""
    minimum = cfg["fingerprint_minimum_frames"]
    if len(query) < minimum:
        return []
    votes = Counter()
    bucket = cfg["fingerprint_offset_bucket"]
    for qpos in np.linspace(
        0, len(query) - 1, min(len(query), cfg["fingerprint_anchors"]), dtype=int
    ):
        word = int(query[qpos])
        for shift in (0, 8, 16):
            occurrences = inverted.get((shift, (word >> shift) & 65535), [])
            if len(occurrences) > cfg["fingerprint_max_anchor_occurrences"]:
                continue
            for ref_id, position in occurrences:
                offset = position - int(qpos)
                votes[(ref_id, round(offset / bucket) * bucket)] += 1
    best = {}
    popcount = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for (ref_id, center), count in votes.most_common(cfg["fingerprint_max_candidates"]):
        if count < cfg["fingerprint_minimum_votes"]:
            break
        reference = references[ref_id]
        for offset in range(center - bucket, center + bucket + 1):
            qstart, rstart = max(0, -offset), max(0, offset)
            n = min(len(query) - qstart, len(reference) - rstart)
            if (
                n < minimum
                or n / len(query) < cfg["fingerprint_minimum_query_coverage"]
            ):
                continue
            bits = np.bitwise_xor(
                query[qstart : qstart + n], reference[rstart : rstart + n]
            ).view(np.uint8)
            error = float(popcount[bits].mean() / 8)
            if error <= cfg["fingerprint_max_bit_error"] and error < best.get(
                ref_id, {}
            ).get("bit_error", 1):
                best[ref_id] = {
                    "bit_error": error,
                    "reference_offset_frames": offset,
                    "matched_frames": n,
                    "query_coverage": n / len(query),
                    "anchor_votes": count,
                }
    return [dict(reference_index=i, **value) for i, value in best.items()]


def fingerprint_matches(rows, cfg):
    references, inverted, matches = [], defaultdict(list), []
    # Long Saraga references first, then HF clips by descending length: short queries
    # can be matched at arbitrary offsets in either corpus, including internal HF reuse.
    ordered = sorted(
        rows,
        key=lambda r: (
            r["source_dataset"] != "saraga_hindustani_1.5",
            -r.get("duration_seconds", 0),
            r["inventory_id"],
        ),
    )
    for index, row in enumerate(ordered):
        fp = row.get("audio_fingerprint")
        query = (
            np.fromfile(ROOT / fp["path"], dtype="<u4")
            if fp
            else np.array([], dtype="<u4")
        )
        if row["source_dataset"] != "saraga_hindustani_1.5":
            for match in find_subclip(query, references, inverted, cfg):
                ref = ordered[match.pop("reference_index")]
                matches.append(
                    dict(
                        a=row["inventory_id"],
                        b=ref["inventory_id"],
                        cross_source=row["source_dataset"] != ref["source_dataset"],
                        status="unreviewed_fingerprint_candidate",
                        **match,
                    )
                )
        references.append(query)
        for position, word in enumerate(query):
            word = int(word)
            for shift in (0, 8, 16):
                inverted[(shift, (word >> shift) & 65535)].append((index, position))
        if index % 100 == 0:
            print(
                f"Fingerprint query {index + 1}/{len(ordered)}; candidates={len(matches)}",
                flush=True,
            )
    return matches


def group_and_protect(rows, links):
    parent = {r["inventory_id"]: r["inventory_id"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    # Parent videos and existing exact duplicate groups are indivisible.
    for key in [
        "parent_recording_id",
        "file_checksum",
        "decoded_pcm_sha256",
        "original_duplicate_group",
    ]:
        seen = {}
        for row in rows:
            value = row.get(key)
            if value:
                if value in seen:
                    union(row["inventory_id"], seen[value])
                seen[value] = row["inventory_id"]
    for link in links:
        union(link["a"], link["b"])
    protected = {
        find(r["inventory_id"]) for r in rows if r.get("source_split") == "test"
    }
    candidate_members = {x for link in links for x in (link["a"], link["b"])}
    for row in rows:
        row["leakage_group"] = find(row["inventory_id"])
        row["data_role"] = (
            "evaluation_only" if row["leakage_group"] in protected else "learning_pool"
        )
        row["split"] = (
            "protected_external_test"
            if row["data_role"] == "evaluation_only"
            else "unassigned"
        )
        row["fingerprint_review_required"] = row["inventory_id"] in candidate_members
        row["eligible_for_fitting"] = False
        row["eligible_for_reference_index"] = False
        row["eligibility_reason"] = (
            "Registry integration only; experiment splits and review not finalised"
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "AI_system/configs/merge_sources.json"
    )
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    source = ROOT / cfg["download_root"]
    if not args.skip_download:
        snapshot_download(
            cfg["dataset_id"],
            repo_type="dataset",
            revision=cfg["revision"],
            local_dir=source,
            allow_patterns=["*/*.mp3", "metadata.csv", "README.md", "LICENSE"],
            max_workers=cfg["download_workers"],
        )
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "COMPLETE").unlink(missing_ok=True)
    (out / "fingerprints").mkdir(exist_ok=True)
    saraga_path = ROOT / cfg["saraga_inventory"]
    saraga = [json.loads(line) for line in saraga_path.read_text().splitlines()]
    if (saraga_path.parent / "COMPLETE").read_text().strip() != checksum(saraga_path):
        raise ValueError("Saraga inventory completion hash mismatch")
    known = {}
    for r in saraga:
        for label in r["raag_labels"]:
            key = normalized_name(label["name_canonical"])
            value = (label["uuid"], label["name_canonical"])
            if key in known and known[key] != value:
                raise ValueError(f"Ambiguous Saraga identity for {key}")
            known[key] = value
    metadata = list(csv.DictReader((source / "metadata.csv").open()))
    expected = {r["file_name"] for r in metadata}
    actual = {p.relative_to(source).as_posix() for p in source.glob("*/*.mp3")}
    if expected != actual or len(expected) != len(metadata):
        raise ValueError(
            "Metadata/audio membership mismatch or repeated metadata filenames"
        )
    media_cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    audit_code_hash = checksum(Path(inspect_media.__code__.co_filename))
    cache_path = out / "hf_audit.jsonl"
    previous = (
        {
            r["relative_path"]: r
            for r in map(json.loads, cache_path.read_text().splitlines())
        }
        if cache_path.exists()
        else {}
    )

    def inspect(m):
        name = m["file_name"]
        path = source / name
        label, split, video, chunk = parse_clip_name(name)
        if label != m["label"]:
            raise ValueError(f"Folder/metadata label disagreement: {name}")
        digest = checksum(path)
        old = previous.get(name)
        if (
            old
            and old["file_checksum"] == digest
            and old["decode_ok"]
            and old.get("revision") == cfg["revision"]
            and old.get("media_config") == media_cfg
            and old.get("merge_config_hash") == config_hash
            and old.get("media_audit_code_sha256") == audit_code_hash
        ):
            fp = Path(old["audio_fingerprint"]["path"])
            if fp.is_file() and checksum(fp) == old["audio_fingerprint"]["sha256"]:
                return old
        mapping = known.get(normalized_name(label))
        status = "exact_normalized_name" if mapping else "source_specific_unmapped"
        if label in cfg["approved_aliases"]:
            mapping = known[normalized_name(cfg["approved_aliases"][label])]
            status = "configured_approved_alias"
        proposed = cfg["proposed_aliases"].get(label)
        row = {
            "inventory_id": "hf-"
            + hashlib.sha256(
                (cfg["revision"] + ":" + name + ":" + digest).encode()
            ).hexdigest()[:24],
            "source_dataset": cfg["dataset_id"],
            "revision": cfg["revision"],
            "relative_path": name,
            "source_path": str(path),
            "file_checksum": digest,
            "bytes": path.stat().st_size,
            "decode_ok": False,
            "notes": [],
            "parent_recording_id": "youtube:" + video,
            "source_video_id": video,
            "chunk_index": chunk,
            "source_split": split,
            "source_offset_s": None,
            "artist_canonical": None,
            "artist_disjoint_eligibility": "unresolved_missing_artist",
            "annotations": {
                "tonic_hz": float(m["tonic_hz"]),
                "usage": "diagnostic_only_not_an_inference_input",
            },
            "raag_labels": [
                {
                    "name_raw": label,
                    "name_canonical": mapping[1] if mapping else label,
                    "uuid": mapping[0] if mapping else None,
                    "concept_id": mapping[0] if mapping else "hf:" + label,
                    "mapping_status": status,
                    "proposed_alias": proposed,
                    "confidence": None,
                    "source": f"{cfg['dataset_id']}@{cfg['revision']}/metadata.csv",
                    "scope": "excerpt_source_annotation",
                }
            ],
            "license": None,
            "curated_license": "CC-BY-NC-SA-4.0",
            "license_source": f"{cfg['dataset_id']}@{cfg['revision']}/LICENSE",
            "raw_audio_rights": "not_granted_by_curator",
            "media_config": media_cfg,
            "merge_config_hash": config_hash,
            "media_audit_code_sha256": audit_code_hash,
        }
        return inspect_media(path, out, media_cfg, row)

    hf = []
    with ThreadPoolExecutor(max_workers=cfg["audit_workers"]) as pool:
        for i, row in enumerate(pool.map(inspect, metadata), 1):
            hf.append(row)
            if i % 100 == 0:
                print(f"Audited {i}/{len(metadata)} HF clips", flush=True)
    cache_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in hf))
    for r in saraga:
        r["parent_recording_id"] = "saraga:" + str(r.get("mbid") or r["inventory_id"])
        r["original_duplicate_group"] = r["duplicate_group"]
        r["source_split"] = None
        for label in r["raag_labels"]:
            label["concept_id"] = label["uuid"]
    rows = saraga + hf
    if len({r["inventory_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate asset IDs")
    links = fingerprint_matches(rows, cfg)
    rows = group_and_protect(rows, links)
    text = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows
    )
    (out / "assets.jsonl").write_text(text)
    frame = pd.DataFrame(rows)
    for col in frame:
        if any(isinstance(x, (dict, list)) for x in frame[col]):
            frame[col] = frame[col].map(lambda x: json.dumps(x, ensure_ascii=False))
    frame.to_parquet(out / "assets.parquet", index=False)
    frame.to_csv(out / "assets.csv", index=False)
    (out / "duplicate_candidates.json").write_text(json.dumps(links, indent=2) + "\n")
    source_split_groups = defaultdict(set)
    for r in hf:
        source_split_groups[r["source_split"]].add(r["source_video_id"])
    aliases = [
        {
            "source_name": k["name_raw"],
            "canonical_name": k["name_canonical"],
            "mapping_status": k["mapping_status"],
            "proposed_alias": k["proposed_alias"],
        }
        for k in {
            r["raag_labels"][0]["name_raw"]: r["raag_labels"][0] for r in hf
        }.values()
    ]
    pd.DataFrame(aliases).sort_values("source_name").to_csv(
        out / "label_mapping.csv", index=False
    )
    summary = {
        "schema_version": "merged-inventory-1.0",
        "revision": cfg["revision"],
        "config_sha256": config_hash,
        "saraga_manifest_sha256": checksum(saraga_path),
        "merge_script_sha256": checksum(Path(__file__)),
        "media_audit_code_sha256": audit_code_hash,
        "assets": len(rows),
        "saraga_recordings": len(saraga),
        "hf_clips": len(hf),
        "hf_source_videos": len({r["source_video_id"] for r in hf}),
        "hf_original_splits": dict(Counter(r["source_split"] for r in hf)),
        "source_video_split_overlap": sorted(
            source_split_groups["train"] & source_split_groups["test"]
        ),
        "hf_duration_hours": sum(r.get("duration_seconds", 0) for r in hf) / 3600,
        "hf_decoded_ok": sum(r["decode_ok"] for r in hf),
        "hf_audio_bytes": sum(r["bytes"] for r in hf),
        "hf_sample_rates": dict(Counter(r.get("sample_rate_original") for r in hf)),
        "hf_channels": dict(Counter(r.get("channels_original") for r in hf)),
        "hf_decoder_warning_clips": sum(bool(r.get("decoder_messages")) for r in hf),
        "supplied_hf_labels": len(aliases),
        "label_mapping_status": dict(Counter(r["mapping_status"] for r in aliases)),
        "registered_concept_ids": len(
            {l["concept_id"] for r in rows for l in r["raag_labels"]}
        ),
        "fingerprint_candidate_pairs": len(links),
        "cross_source_candidates": sum(x["cross_source"] for x in links),
        "role_counts": dict(Counter(r["data_role"] for r in rows)),
        "protected_original_non_test_assets": sum(
            r["data_role"] == "evaluation_only" and r["source_split"] != "test"
            for r in rows
        ),
        "failed_assets": [r["inventory_id"] for r in rows if not r["decode_ok"]],
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "config": cfg,
        "limitations": [
            "No artist-disjoint split certification",
            "Subclip search is heuristic, not exhaustive",
            "Labels are source annotations, not independently verified",
            "No training or reference-index eligibility granted",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "COMPLETE").write_text(summary["sha256"] + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
