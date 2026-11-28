"""Verified summaries joined to one completed stage and one explicit cache protocol."""

import json
from pathlib import Path

import numpy as np
from ragsense.common import ROOT, digest, file_hash, load_config, read_rows


def load_stage(cfg):
    output = ROOT / cfg["output_root"]
    marker = json.loads((output / "COMPLETE").read_text())
    report = json.loads((output / "report.json").read_text())
    identity = json.loads((output / "identity.json").read_text())
    if digest(cfg) != report["config_hash"] or digest(identity) != marker["identity"]:
        raise ValueError("Frozen stage configuration/identity mismatch")
    if file_hash(output / "report.json") != marker["report_sha256"]:
        raise ValueError("Stage report checksum mismatch")
    for filename, key in [
        ("chunks.jsonl", "chunk_index_sha256"),
        ("recordings.jsonl", "recordings_sha256"),
    ]:
        if file_hash(output / filename) != report[key]:
            raise ValueError(f"Stage checksum mismatch: {filename}")
    records = read_rows(output / "recordings.jsonl")
    chunks = read_rows(output / "chunks.jsonl")
    by = {r["inventory_id"]: r for r in records}
    if len(by) != len(records):
        raise ValueError("Duplicate stage asset identity")
    for chunk in chunks:
        row = by[chunk["inventory_id"]]
        if chunk["file_checksum"] != row["file_checksum"]:
            raise ValueError("Chunk/recording checksum disagreement")
        for exp in ["primary", "combined"]:
            if chunk[exp + "_split"] != row[exp + "_split"]:
                raise ValueError("Chunk/recording split disagreement")
    return output, report, by, chunks


def load_settings(path=None):
    cfg = json.loads(
        Path(path or ROOT / "AI_system/configs/retrieval.json").read_text()
    )
    if not cfg["k_candidates"] or any(
        not isinstance(k, int) or k <= 0 for k in cfg["k_candidates"]
    ):
        raise ValueError("Invalid k candidates")
    if (
        cfg["default_k"] <= 0
        or cfg["query_batch_size"] <= 0
        or not 0 < cfg["norm_tolerance"] < 0.1
    ):
        raise ValueError("Invalid retrieval settings")
    return cfg


def unit_summary(vector, dimension, tolerance):
    z = np.asarray(vector, dtype=np.float32)
    if z.shape != (dimension,) or not np.isfinite(z).all():
        raise ValueError("Invalid summary dimensions/values")
    norm = float(np.linalg.norm(z))
    if norm <= 0 or abs(norm - 1) > tolerance:
        raise ValueError("Summary is not a unit vector")
    return z / norm


class Catalog:
    def __init__(self, settings):
        from ragsense.features.cache import FeatureCache

        self.settings = settings
        self.pipeline = load_config(ROOT / settings["pipeline_config"])
        self.output, self.report, self.records, self.chunks = load_stage(self.pipeline)
        from ragsense.evaluation.protection import apply_protection

        self.excluded_groups = apply_protection(settings, self.report, self.records)
        protocol_id = settings["feature_protocol"]
        if (
            not isinstance(protocol_id, str)
            or len(protocol_id) != 64
            or any(c not in "0123456789abcdef" for c in protocol_id)
        ):
            raise ValueError(
                "Pin feature_protocol in retrieval configuration before indexing"
            )
        self.cache_root = self.output / "features" / protocol_id
        self.protocol = json.loads((self.cache_root / "protocol.json").read_text())
        if digest(self.protocol) != protocol_id:
            raise ValueError("Feature protocol checksum mismatch")
        encoder = self.protocol["encoder_config"]
        current = json.loads((ROOT / self.pipeline["encoder_config"]).read_text())
        if encoder != current:
            raise ValueError(
                "Feature encoder configuration differs from selected pipeline"
            )
        self.dimension = (
            2
            * len(encoder["selected_layers_one_based"])
            * encoder["expected_hidden_size"]
        )
        self.cache = FeatureCache(
            self.cache_root,
            self.protocol,
            self.pipeline["cache_min_free_gib"],
            self.pipeline["cache_max_gib"],
        )

    def allowed(self, record):
        return record["leakage_group"] not in self.excluded_groups

    def read(self, chunk):
        info = self.cache.get(chunk, validate_arrays=False)
        if info is None:
            raise ValueError(
                f"Missing requested cached feature: {chunk['inventory_id']}:{chunk['chronological_index']}"
            )
        if info["status"] != "ok":
            return None, info
        key = info["cache_key"]
        path = self.cache_root / key[:2] / key / "features.npz"
        with np.load(path, allow_pickle=False) as data:
            z = unit_summary(
                data["summary"], self.dimension, self.settings["norm_tolerance"]
            )
        return z, dict(info, feature_path=str(path))

    def reference(self, chunk, info, experiment):
        r = self.records[chunk["inventory_id"]]
        return {
            "chunk_id": chunk["chunk_id"],
            "inventory_id": r["inventory_id"],
            "chronological_index": chunk["chronological_index"],
            "label_id": r["final_label"]["concept_id"] if r["final_label"] else None,
            "label_name": r["final_label"]["name_canonical"]
            if r["final_label"]
            else None,
            "label_raw": r["final_label"]["name_raw"] if r["final_label"] else None,
            "split": r[experiment + "_split"],
            "fit_eligible": r[experiment + "_fit_eligible"],
            "data_role": r["data_role"],
            "parent_recording_id": r["parent_recording_id"],
            "evidence_group": r["leakage_group"],
            "split_group": r["split_group"],
            "artist": r.get("principal_artist"),
            "all_artist_ids": sorted(
                {
                    a["mbid"]
                    for a in r.get("all_artists", [])
                    + [r.get("principal_artist") or {}]
                    if a.get("mbid")
                }
            ),
            "source_dataset": r["source_dataset"],
            "source_split": r["source_split"],
            "file_checksum": r["file_checksum"],
            "audio_path": str(
                ROOT / self.pipeline["dataset_root"] / chunk["audio_path"]
            ),
            "start_s": chunk["start_s"],
            "end_s": chunk["end_s"],
            "valid_duration_s": chunk["valid_duration_s"],
            "feature_checksum": info.get("feature_sha256"),
            "cache_key": info["cache_key"],
        }
