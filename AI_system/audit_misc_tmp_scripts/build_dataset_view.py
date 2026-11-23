"""Materialise a coherent, read-only-by-convention view using relative symlinks."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from audit_saraga import ROOT, checksum


def slug(value):
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", value)
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    if not value:
        raise ValueError("Empty path component after normalisation")
    return value


def plan_view(rows, cfg, root=ROOT):
    allowed = [(root / p).resolve() for p in cfg["source_roots"]]
    groups = defaultdict(list)
    names = {}
    for row in rows:
        labels = row["raag_labels"]
        if len(labels) > 1:
            raise ValueError(
                "Multilabel placement needs an explicit policy, not audio duplication"
            )
        raag = slug(labels[0]["name_canonical"]) if labels else cfg["unlabelled_folder"]
        if Path(raag).name != raag or raag in {".", ".."}:
            raise ValueError("Unsafe raag directory")
        if row["source_dataset"] == "saraga_hindustani_1.5":
            performance = (
                "saraga_"
                + slug(row.get("performance_title") or "performance")
                + "_"
                + row["inventory_id"].removeprefix("saraga-")
            )
        else:
            performance = "youtube_" + row["source_video_id"]
            if not re.fullmatch(r"youtube_[A-Za-z0-9_-]{11}", performance):
                raise ValueError("Invalid YouTube source group")
        relative = Path(raag) / performance
        identity = (
            labels[0].get("concept_id") if labels else None,
            row["parent_recording_id"],
        )
        if relative in names and names[relative] != identity:
            raise ValueError(f"Folder collision: {relative}")
        names[relative] = identity
        source = Path(row["source_path"])
        if (
            source.is_symlink()
            or not source.is_file()
            or not any(source.resolve().is_relative_to(p) for p in allowed)
        ):
            raise ValueError(f"Invalid/out-of-root source audio: {source}")
        if checksum(source) != row["file_checksum"]:
            raise ValueError(f"Raw audio changed since inventory: {source}")
        groups[relative].append(row)
    return groups


def verify_view(destination, manifest):
    links = 0
    for row in manifest:
        for entry in row["related_files"]:
            link = destination / entry["view_path"]
            if (
                not link.is_symlink()
                or os.path.isabs(os.readlink(link))
                or link.resolve() != Path(entry["source_path"]).resolve()
            ):
                raise ValueError(f"Invalid/broken view link: {link}")
            if checksum(link) != entry["sha256"]:
                raise ValueError(f"View/source checksum mismatch: {link}")
            links += 1
    return links


def build_view(rows, cfg, root=ROOT):
    if cfg["storage"] != "relative_symlinks":
        raise ValueError(
            "Only explicitly configured relative symlink views are supported"
        )
    destination = root / cfg["destination"]
    registry = root / cfg["registry"]
    digest = checksum(registry)
    config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if destination.is_symlink():
        raise ValueError("Dataset destination must not be a symlink")
    if destination.exists() and any(destination.iterdir()):
        header = json.loads((destination / "_dataset.json").read_text())
        if (
            header["registry_sha256"] != digest
            or header["config_sha256"] != config_hash
        ):
            raise ValueError(
                "Existing dataset belongs to another registry/config; choose a new destination"
            )
        manifest = [
            json.loads(line)
            for line in (destination / "manifest.jsonl").read_text().splitlines()
        ]
        if checksum(destination / "manifest.jsonl") != header["manifest_sha256"]:
            raise ValueError("Existing view manifest was changed")
        verify_view(destination, manifest)
        return header
    groups = plan_view(rows, cfg, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".AI_sys_build_", dir=destination.parent
    ) as temp:
        staging = Path(temp)
        staging.chmod(0o755)
        manifest = []
        total_links = 0
        for relative, assets in sorted(groups.items()):
            folder = staging / relative
            folder.mkdir(parents=True)
            sources = {}
            for row in assets:
                audio = Path(row["source_path"])
                related = (
                    sorted(audio.parent.iterdir())
                    if row["source_dataset"] == "saraga_hindustani_1.5"
                    else [audio]
                )
                for source in related:
                    if not source.is_file() or source.name.startswith("."):
                        continue
                    if source.is_symlink() or source.name in {"performance.json"}:
                        raise ValueError(f"Unexpected source sidecar: {source}")
                    if source.name in sources and sources[source.name] != source:
                        raise ValueError(f"Sidecar filename collision: {source.name}")
                    sources[source.name] = source
            entries = []
            for name, source in sorted(sources.items()):
                final_link = destination / relative / name
                (folder / name).symlink_to(os.path.relpath(source, final_link.parent))
                entries.append(
                    {
                        "view_path": (relative / name).as_posix(),
                        "source_path": str(source),
                        "sha256": checksum(source),
                    }
                )
            # HF metadata rows are preserved here rather than falsely linking a whole
            # source-wide metadata.csv as if it described only this performance.
            metadata = {
                "parent_recording_id": assets[0]["parent_recording_id"],
                "continuous_recording_available": assets[0]["source_dataset"]
                == "saraga_hindustani_1.5",
                "read_only_view": True,
                "source_assets": assets,
                "warning": "Do not concatenate excerpt indices or infer split/label eligibility from folders",
            }
            (folder / "performance.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
            )
            for row in assets:
                manifest.append(
                    {
                        "inventory_id": row["inventory_id"],
                        "audio_path": (
                            relative / Path(row["source_path"]).name
                        ).as_posix(),
                        "performance_path": relative.as_posix(),
                        "related_files": entries if row is assets[0] else [],
                        "source_path": row["source_path"],
                        "file_checksum": row["file_checksum"],
                        "parent_recording_id": row["parent_recording_id"],
                        "leakage_group": row["leakage_group"],
                        "data_role": row["data_role"],
                        "source_split": row["source_split"],
                        "eligible_for_fitting": row["eligible_for_fitting"],
                        "eligible_for_reference_index": row[
                            "eligible_for_reference_index"
                        ],
                        "raag_labels": row["raag_labels"],
                    }
                )
            total_links += len(entries)
        text = "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
            for row in manifest
        )
        (staging / "manifest.jsonl").write_text(text)
        summary = {
            "schema_version": "dataset-view-1.0",
            "storage": cfg["storage"],
            "registry": str(registry),
            "registry_sha256": digest,
            "config_sha256": config_hash,
            "manifest_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "audio_assets": len(rows),
            "performance_folders": len(groups),
            "raag_folders": len({p.parts[0] for p in groups}),
            "related_file_links": total_links,
            "source_counts": dict(Counter(r["source_dataset"] for r in rows)),
            "role_counts": dict(Counter(r["data_role"] for r in rows)),
            "source_roots": cfg["source_roots"],
            "raw_sources_required": True,
        }
        (staging / "_dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
        # Staging and final folders have the same depth, so relative targets agree.
        verify_view(staging, manifest)
        if destination.exists():
            destination.rmdir()  # Only succeeds for the pre-existing empty directory.
        staging.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "AI_system/configs/dataset_view.json"
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    registry = ROOT / cfg["registry"]
    if checksum(registry) != (registry.parent / "COMPLETE").read_text().strip():
        raise ValueError("Registry is incomplete or changed")
    rows = [json.loads(line) for line in registry.read_text().splitlines()]
    print(json.dumps(build_view(rows, cfg), indent=2))


if __name__ == "__main__":
    main()
