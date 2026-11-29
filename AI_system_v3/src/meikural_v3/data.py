"""Import corrected immutable roles and prepare a separate V3 manifest."""

import importlib.metadata
import json
from collections import Counter, defaultdict
from pathlib import Path

from ragsense.features.catalog import Catalog, load_settings

from meikural_v3.common import (
    ROOT,
    digest,
    file_hash,
    output,
    read_rows,
    save_json,
    write_rows,
    writer,
)

ROLE_MAP = {
    "train": "fit",
    "selection": "selection",
    "calibration": "calibration_fit",
    "ood_calibration": "development_unknown",
}


class Registry:
    def __init__(self, cfg):
        self.cfg = cfg
        self.catalog = Catalog(load_settings(ROOT / cfg["retrieval_config"]))
        from ragsense.features.cache import extraction_code_hashes

        if extraction_code_hashes() != self.catalog.protocol["code"]:
            raise ValueError("Shared frozen extraction source drift")
        if any(
            importlib.metadata.version(name) != version
            for name, version in self.catalog.protocol["versions"].items()
        ):
            raise ValueError(
                "Runtime cannot silently mix a different shared encoder package protocol"
            )
        source = ROOT / cfg["source_inventory"]
        if file_hash(source) != cfg["source_inventory_sha256"]:
            raise ValueError("Upstream inventory changed; new V3 profile required")
        imported = read_rows(source)
        self.rows = []
        groups = {}
        for row in imported:
            raw = self.catalog.records[row["inventory_id"]]
            if row["role"] not in ROLE_MAP or not self.catalog.allowed(raw):
                raise ValueError("Unsupported/quarantined source role")
            role = ROLE_MAP[row["role"]]
            if row["file_checksum"] != raw["file_checksum"]:
                raise ValueError("Source identity drift")
            if role == "fit" and (
                raw["combined_split"] != "train"
                or not raw["combined_fit_eligible"]
                or raw["data_role"] == "evaluation_only"
            ):
                raise ValueError("Protected source cannot fit")
            group = row["evidence_group"]
            if groups.setdefault(group, role) != role:
                raise ValueError("Parent component crosses roles")
            artist_ids = sorted(
                {
                    a["mbid"]
                    for a in raw.get("all_artists", [])
                    + [raw.get("principal_artist") or {}]
                    if a.get("mbid")
                }
            )
            self.rows.append(
                dict(
                    row,
                    role=role,
                    source_role=row["role"],
                    artist_ids=artist_ids,
                    source_split=raw["source_split"],
                    fit=role == "fit",
                    reference_memory=role == "fit",
                    discovery_memory=False,
                )
            )
        if cfg.get("role_overlay"):
            path = ROOT / cfg["role_overlay"]
            if file_hash(path) != cfg["role_overlay_sha256"]:
                raise ValueError("Role overlay checksum changed")
            overlay = json.loads(path.read_text())
            if (
                cfg.get("fixed_epoch_refit")
                and overlay.get("scope") != "fixed_epoch_source_refit"
            ):
                raise ValueError(
                    "Fixed refitting requires its explicit role-reclassification snapshot"
                )
            if overlay["base_registry_identity"] != digest(self.rows):
                raise ValueError("Role overlay belongs to another source snapshot")
            transitions = {
                "calibration_fit": {
                    "calibration_fit",
                    "policy_validation",
                    "release_audit",
                },
                "development_unknown": {
                    "development_unknown",
                    "unknown_policy",
                    "unknown_audit",
                },
            }
            replacement = None
            if overlay.get("scope") == "fixed_epoch_source_refit":
                if not cfg.get("fixed_epoch_refit") or not cfg.get("replacement_test"):
                    raise ValueError(
                        "Refitting development roles requires a pinned replacement test audit"
                    )
                from ragsense.evaluation.handpicked import protected_config

                replacement = cfg["replacement_test"]
                if (
                    file_hash(ROOT / replacement["config"])
                    != replacement["config_sha256"]
                    or file_hash(ROOT / replacement["protection"])
                    != replacement["protection_sha256"]
                ):
                    raise ValueError("Replacement-test audit changed")
                _, _, replacement_protection = protected_config(
                    json.loads((ROOT / replacement["config"]).read_text())
                )
                if not set(replacement_protection["excluded_evidence_groups"]) <= set(
                    overlay["exclude_groups"]
                ):
                    raise ValueError(
                        "Refit overlay omitted replacement-test overlap components"
                    )
                transitions = {
                    role: {"fit"}
                    for role in ("selection", "calibration_fit", "development_unknown")
                }
            if not set(overlay["assignments"]) <= set(groups):
                raise ValueError("Unknown role-overlay parent")
            for row in self.rows:
                role = overlay["assignments"].get(row["evidence_group"], row["role"])
                if role != row["role"] and role not in transitions.get(
                    row["role"], set()
                ):
                    raise ValueError(
                        "Role overlay cannot promote protected data to fitting"
                    )
                row.update(role=role, fit=role == "fit", reference_memory=role == "fit")
            if replacement:
                excluded = set(overlay["exclude_groups"])
                self.rows = [
                    r
                    for r in self.rows
                    if r["evidence_group"] not in excluded
                    and self.catalog.records[r["inventory_id"]]["leakage_group"]
                    not in excluded
                ]
        self.full_identity = digest(self.rows)
        if cfg.get("episode_manifest"):
            path = ROOT / cfg["episode_manifest"]
            if file_hash(path) != cfg["episode_manifest_sha256"]:
                raise ValueError("Episode manifest changed")
            episode = json.loads(path.read_text())
            if episode["registry_identity"] != self.full_identity:
                raise ValueError("Episode belongs to another registry")
            selected = set(episode["inventory_ids"])
            if not selected or not selected <= {r["inventory_id"] for r in self.rows}:
                raise ValueError("Episode has unknown/empty source roster")
            self.rows = [row for row in self.rows if row["inventory_id"] in selected]
        self.by_id = {r["inventory_id"]: r for r in self.rows}
        self.labels = sorted({r["label_id"] for r in self.rows if r["role"] == "fit"})
        self.names = {r["label_id"]: r["label"] for r in self.rows}
        self.identity = digest(self.rows)
        self.external_cfg = json.loads(
            (ROOT / "AI_system/configs/handpicked_v2.json").read_text()
        )
        self.external = json.loads(
            (ROOT / self.external_cfg["output_root"] / "protection.json").read_text()
        )
        self.evaluation_external = self.external
        self.replacement_cfg = None
        if cfg.get("replacement_test"):
            pinned = cfg["replacement_test"]
            self.replacement_cfg = json.loads((ROOT / pinned["config"]).read_text())
            self.replacement_external = json.loads(
                (ROOT / pinned["protection"]).read_text()
            )
            if {r["file_checksum"] for r in self.external["assets"]} & {
                r["file_checksum"] for r in self.replacement_external["assets"]
            }:
                raise ValueError(
                    "Replacement test contains an already exposed handpicked recording"
                )
            self.external = dict(
                self.external,
                assets=self.external["assets"] + self.replacement_external["assets"],
            )
        self.by_checksum = defaultdict(list)
        for row in self.catalog.records.values():
            self.by_checksum[row["file_checksum"]].append(row)

    def origin(self, path):
        path = Path(path).resolve()
        checksum = file_hash(path)
        matches = self.by_checksum.get(checksum, [])
        external = [
            r for r in self.external["assets"] if r["file_checksum"] == checksum
        ]
        protected = (
            path.is_relative_to((ROOT / self.external_cfg["root"]).resolve())
            or bool(
                self.replacement_cfg
                and path.is_relative_to((ROOT / self.replacement_cfg["root"]).resolve())
            )
            or bool(external)
            or any(
                r["combined_split"] != "train"
                or r["data_role"] == "evaluation_only"
                or not self.catalog.allowed(r)
                for r in matches
            )
        )
        row = (matches + external + [{}])[0]
        return {
            "file_checksum": checksum,
            "known_assets": [r["inventory_id"] for r in matches + external],
            "protected": protected,
            "learning_eligibility": "protected_evaluation_or_quarantined"
            if protected
            else "existing_training_source"
            if matches
            else "duplicate_audit_required",
            "evidence_group": row.get(
                "leakage_group",
                row.get("evidence_group", "unregistered-" + checksum[:24]),
            ),
            "parent_recording_id": row.get("parent_recording_id"),
        }

    def summary(self):
        groups = {r["evidence_group"]: r["role"] for r in self.rows}
        support = defaultdict(set)
        for row in self.rows:
            if row["role"] == "fit":
                support[row["label_id"]].add(row["evidence_group"])
        return {
            "version": self.cfg["version"],
            "identity": self.identity,
            "assets": len(self.rows),
            "classes": len(self.labels),
            "roles": dict(Counter(r["role"] for r in self.rows)),
            "group_roles": dict(Counter(groups.values())),
            "training_parent_support": {k: len(v) for k, v in support.items()},
            "policy_validation_groups": sum(
                v == "policy_validation" for v in groups.values()
            ),
            "release_audit_groups": sum(v == "release_audit" for v in groups.values()),
            "limitations": [
                "Combined exploratory profile; HF artists unresolved",
                "Policy/audit roles are sparse development evidence, not universal acceptance support",
                "Original final/OOD and handpicked sources remain nonlearning",
            ],
        }

    def assert_external_stable(self):
        from ragsense.evaluation.handpicked import external_files_identity

        if (
            self.replacement_cfg
            and external_files_identity(self.replacement_cfg)
            != self.replacement_external["external_listing_sha256"]
        ):
            raise ValueError("Replacement external listing drift")

        if (
            external_files_identity(self.external_cfg)
            != self.external["external_listing_sha256"]
        ):
            raise ValueError(
                "Protected external listing drift; a new audited version is required"
            )


def audit(cfg):
    registry = Registry(cfg)
    base = output(cfg)
    report = registry.summary()
    marker = base / "registry.json"
    if (
        marker.exists()
        and json.loads(marker.read_text())["identity"] != report["identity"]
    ):
        raise ValueError("Registry changed; choose a new version")
    write_rows(base / "recordings.jsonl", registry.rows)
    save_json(marker, report)
    return report


def prepare(cfg, limit=None):
    from meikural_v3.features import Features

    registry = Registry(cfg)
    if limit is None:
        registry.assert_external_stable()
    audit(cfg)
    selected = registry.rows if limit is None else registry.rows[:limit]
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive")
    base = output(cfg)
    results, failures = [], []
    with writer(base / ".prepare.lock"):
        extractor = Features(cfg, registry)
        existing = base / "preparation.json"
        if limit is None and existing.exists():
            old = json.loads(existing.read_text())
            if (
                old["feature_protocol"] != extractor.protocol
                or old["identity"] != registry.identity
            ):
                raise ValueError("Preparation protocol changed; choose a new version")
            if old["complete"] and not old["limited"] and not old["failures"]:
                if {r["inventory_id"] for r in old["results"]} != set(registry.by_id):
                    raise ValueError("Completed preparation roster is incomplete")
                for row in old["results"]:
                    if file_hash(row["receipt"]) != row["receipt_sha256"]:
                        raise ValueError("Completed preparation receipt changed")
                    source = registry.by_id[row["inventory_id"]]
                    extractor.prepare(source["source_path"], source)
                return old
        for i, row in enumerate(selected, 1):
            try:
                receipt = extractor.prepare(row["source_path"], row)
                results.append(
                    {
                        "inventory_id": row["inventory_id"],
                        "receipt": receipt,
                        "receipt_sha256": file_hash(receipt),
                    }
                )
            except (ValueError, RuntimeError, OSError) as error:
                failures.append(
                    {"inventory_id": row["inventory_id"], "error": str(error)}
                )
            print(f"Prepared {i}/{len(selected)}; failures={len(failures)}", flush=True)
            report = {
                "identity": registry.identity,
                "feature_protocol": extractor.protocol,
                "complete": i == len(selected),
                "limited": limit is not None,
                "results": results,
                "failures": failures,
            }
            save_json(
                base
                / (
                    "preparation.json"
                    if limit is None
                    else f"preparation_limit_{limit}.json"
                ),
                report,
            )
    if failures:
        raise ValueError(
            "Preparation failures retained in the report; fitting is refused"
        )
    return report


def prepared(cfg, require_full=True):
    registry = Registry(cfg)
    registry.assert_external_stable()
    if any(file_hash(r["source_path"]) != r["file_checksum"] for r in registry.rows):
        raise ValueError("Original source changed after preparation")
    path = output(cfg) / "preparation.json"
    if not path.exists():
        raise ValueError("Run prepare --all before full fitting")
    report = json.loads(path.read_text())
    if (
        report["identity"] != registry.identity
        or not report["complete"]
        or report["failures"]
        or (require_full and report["limited"])
    ):
        raise ValueError("Full preparation required; no partial fitting")
    if {r["inventory_id"] for r in report["results"]} != set(registry.by_id):
        raise ValueError("Incomplete feature coverage")
    for row in report["results"]:
        if file_hash(row["receipt"]) != row["receipt_sha256"]:
            raise ValueError("Preparation receipt changed")
    return registry, report
