"""Reconcile the current release's roles, fitted payloads, snapshots and external reports."""

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import file_hash, save_json
from ragsense.features.cache import extraction_code_hashes
from ragsense.inference.engine import Engine
from ragsense.models.data import load_development
from ragsense.runtime import config, output


def main():
    cfg = config()
    results = {
        "version": cfg["version"],
        "profiles": {},
        "verification_scope": "Artifact/role/mechanics reconciliation; not independent musical validation",
    }
    for experiment in ["primary", "combined"]:
        engine = Engine(cfg, experiment)
        base = output(cfg, experiment)
        _X, rows, _meta = load_development(cfg, experiment)
        roles = defaultdict(set)
        for row in rows:
            roles[row["evidence_group"]].add(row["role"])
        assert all(len(v) == 1 for v in roles.values()), "Parent crosses roles"
        assert extraction_code_hashes() == engine.catalog.protocol["code"]
        for name, sha in engine.head.manifest["source_snapshot"].items():
            assert file_hash(base / "source_snapshot" / name) == sha
        assert engine.calibration["model_sha256"] == file_hash(base / "model.json")
        external = base / "handpicked"
        marker = json.loads((external / "COMPLETE").read_text())
        report = json.loads((external / "report.json").read_text())
        assert (
            marker["report_sha256"] == file_hash(external / "report.json")
            and report["files"] == 20
            and report["window_count"] == 2567
            and report["failed_windows"] == 0
        )
        assert (
            len(list(external.glob("external-*.png"))) == 20
            and len(list(external.glob("external-*.json"))) == 20
        )
        assert not any(
            row["file_checksum"]
            in {a["file_checksum"] for a in engine.external["assets"]}
            for row in rows
        )
        if engine.calibration["ood_threshold_fit_false_known_rate"] is not None:
            assert (
                engine.calibration["ood_threshold_fit_false_known_rate"]
                <= cfg["decision"]["maximum_ood_false_known"] + 1e-12
            )
        results["profiles"][experiment] = {
            "classes": len(engine.head.labels),
            "architecture": engine.head.manifest["architecture"],
            "training_groups": engine.head.manifest["training_groups"],
            "selection_metrics": engine.head.manifest["selection_metrics"],
            "selected_control": engine.head.manifest["selected_control"],
            "device": engine.head.manifest["device"],
            "calibration": engine.calibration,
            "external_metrics": report["closed_set_file_metrics"],
            "decision_counts": report["decision_counts"],
            "accepted_file_coverage": report["accepted_file_coverage"],
            "model_sha256": file_hash(base / "model.json"),
            "windows": len(rows),
            "source_snapshot_verified": True,
        }
    pilot = ROOT / cfg["output_root"] / "phrase_library/manifest.json"
    p = json.loads(pilot.read_text())
    results["phrase_pilot"] = {
        "requested": p["requested"],
        "usable": p["usable"],
        "independent_validation": p["independent_musical_validation"],
    }
    save_json(ROOT / "play_tmp/records/system_implementation.json", results)
    print(
        json.dumps(
            {
                e: {
                    "accuracy": p["external_metrics"]["accuracy"],
                    "top3": p["external_metrics"]["top3_label_recall"],
                    "decisions": p["decision_counts"],
                }
                for e, p in results["profiles"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
