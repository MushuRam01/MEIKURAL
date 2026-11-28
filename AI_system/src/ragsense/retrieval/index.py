"""Immutable, training-only NumPy exact-search indexes."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from ragsense.common import ROOT, digest, file_hash, read_rows, save_json, write_rows
from ragsense.features.catalog import Catalog, load_settings


def validate_references(rows, forbidden_labels):
    if not rows:
        raise ValueError("No usable training references")
    keys = set()
    parent_groups = {}
    group_labels = {}
    for r in rows:
        if (
            r["split"] != "train"
            or not r["fit_eligible"]
            or r["data_role"] == "evaluation_only"
        ):
            raise ValueError("Non-training/protected episode in reference index")
        if not r["label_id"] or r["label_raw"] in forbidden_labels:
            raise ValueError("Unlabelled/OOD reference forbidden")
        key = (r["inventory_id"], r["chronological_index"])
        if key in keys:
            raise ValueError("Duplicate reference row identity")
        keys.add(key)
        if (
            r["parent_recording_id"] in parent_groups
            and parent_groups[r["parent_recording_id"]] != r["evidence_group"]
        ):
            raise ValueError("Parent split across evidence groups")
        if (
            r["evidence_group"] in group_labels
            and group_labels[r["evidence_group"]] != r["label_id"]
        ):
            raise ValueError("Conflicting concept annotations in evidence group")
        parent_groups[r["parent_recording_id"]] = r["evidence_group"]
        group_labels[r["evidence_group"]] = r["label_id"]


class ExactIndex:
    def __init__(self, vectors, references, manifest):
        self.vectors = vectors
        self.references = references
        self.manifest = manifest
        validate_references(references, manifest["forbidden_labels"])
        if (
            vectors.ndim != 2
            or vectors.shape != (len(references), manifest["dimension"])
            or vectors.dtype != np.float32
        ):
            raise ValueError("Index matrix/metadata mismatch")
        for start in range(0, len(vectors), 128):
            block = vectors[start : start + 128]
            if not np.isfinite(block).all() or np.any(
                np.abs(np.linalg.norm(block, axis=1) - 1) > manifest["norm_tolerance"]
            ):
                raise ValueError("Invalid indexed unit vectors")
        self.labels = {r["label_id"]: r["label_name"] for r in references}

    @classmethod
    def load(cls, path):
        path = Path(path)
        m = json.loads((path / "manifest.json").read_text())
        if json.loads((path / "COMPLETE").read_text())["manifest_sha256"] != file_hash(
            path / "manifest.json"
        ):
            raise ValueError("Index completion checksum mismatch")
        for name, key in [
            ("summaries.npy", "vectors_sha256"),
            ("references.jsonl", "references_sha256"),
        ]:
            if file_hash(path / name) != m[key]:
                raise ValueError("Index payload checksum mismatch")
        return cls(
            np.load(path / "summaries.npy", mmap_mode="r", allow_pickle=False),
            read_rows(path / "references.jsonl"),
            m,
        )


def write_index(path, vectors, references, metadata):
    path = Path(path)
    vectors = np.asarray(vectors, dtype=np.float32)
    manifest = dict(
        metadata,
        reference_count=len(references),
        dimension=vectors.shape[1] if vectors.ndim == 2 else 0,
    )
    ExactIndex(vectors, references, manifest)
    if path.exists():
        old = ExactIndex.load(path)
        if old.manifest["build_identity"] != manifest["build_identity"]:
            raise ValueError(
                "Existing index version differs; choose a new output version"
            )
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".index_", dir=path.parent) as temporary:
        staging = Path(temporary)
        np.save(staging / "summaries.npy", vectors, allow_pickle=False)
        write_rows(staging / "references.jsonl", references)
        manifest.update(
            vectors_sha256=file_hash(staging / "summaries.npy"),
            references_sha256=file_hash(staging / "references.jsonl"),
        )
        save_json(staging / "manifest.json", manifest)
        save_json(
            staging / "COMPLETE",
            {"manifest_sha256": file_hash(staging / "manifest.json")},
        )
        staging.rename(path)
    return ExactIndex.load(path)


def build_index(settings, experiment, selected_keys=None):
    catalog = Catalog(settings)
    pipeline = catalog.pipeline
    requested = [
        c
        for c in catalog.chunks
        if catalog.records[c["inventory_id"]][experiment + "_fit_eligible"]
        and catalog.allowed(catalog.records[c["inventory_id"]])
    ]
    scope = "full" if selected_keys is None else "smoke"
    if selected_keys is not None:
        requested = [
            c
            for c in requested
            if (c["inventory_id"], c["chronological_index"]) in selected_keys
        ]
        if len(requested) != len(selected_keys):
            raise ValueError("Smoke selection contains non-fit/unknown rows")
    metadata = {
        "experiment": experiment,
        "scope": scope,
        "forbidden_labels": pipeline["ood_validation_labels"]
        + pipeline["ood_test_labels"],
        "norm_tolerance": settings["norm_tolerance"],
        "feature_protocol": settings["feature_protocol"],
        "stage_chunk_sha256": catalog.report["chunk_index_sha256"],
        "stage_recordings_sha256": catalog.report["recordings_sha256"],
        "encoder_config": catalog.protocol["encoder_config"],
        "dataset_root": pipeline["dataset_root"],
        "extraction_code": catalog.protocol["code"],
        "decoder": catalog.protocol["decoder"],
        "feature_versions": catalog.protocol["versions"],
        "settings": settings,
        "code_sha256": file_hash(__file__),
        "catalog_code_sha256": file_hash(
            ROOT / "AI_system/src/ragsense/features/catalog.py"
        ),
    }
    metadata["pipeline_settings"] = pipeline
    metadata["build_identity"] = digest(
        [metadata, [(c["inventory_id"], c["chronological_index"]) for c in requested]]
    )
    target = (
        ROOT
        / settings["output_root"]
        / experiment
        / ("index" if scope == "full" else "smoke_index")
    )
    if target.exists():
        old = ExactIndex.load(target)
        if old.manifest["build_identity"] != metadata["build_identity"]:
            raise ValueError("Index configuration/source identity changed")
        return old, target
    forbidden_groups = {
        r["leakage_group"]
        for r in catalog.records.values()
        if r[experiment + "_split"]
        not in {"train", "unlabelled_pool", "excluded_missing_artist"}
    }
    vectors = []
    references = []
    failed = []
    for chunk in requested:
        row = catalog.records[chunk["inventory_id"]]
        if (
            row[experiment + "_split"] != "train"
            or row["leakage_group"] in forbidden_groups
        ):
            raise ValueError("Heldout parent/duplicate group in index")
        vector, info = catalog.read(chunk)
        if vector is None:
            failed.append(
                {
                    "inventory_id": chunk["inventory_id"],
                    "chunk_id": chunk["chunk_id"],
                    "reason": info["reason"],
                }
            )
            continue
        references.append(catalog.reference(chunk, info, experiment))
        vectors.append(vector)
    trained = {
        r["final_label"]["concept_id"]
        for r in catalog.records.values()
        if r[experiment + "_fit_eligible"] and catalog.allowed(r)
    }
    metadata.update(
        requested_chunks=len(requested),
        failed_chunks=failed,
        training_concepts_without_usable_references=sorted(
            trained - {r["label_id"] for r in references}
        ),
        label_reference_counts=dict(Counter(r["label_id"] for r in references)),
    )
    result = write_index(
        target, np.asarray(vectors, dtype=np.float32), references, metadata
    )
    return result, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--experiment", choices=["primary", "combined"], required=True)
    args = parser.parse_args()
    index, path = build_index(load_settings(args.config), args.experiment)
    print(
        json.dumps(
            {
                "index_path": str(path),
                "references": len(index.references),
                "concepts": len(index.labels),
                "scope": index.manifest["scope"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
