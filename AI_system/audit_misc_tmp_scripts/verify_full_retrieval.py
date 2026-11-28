"""Reconcile published full-run outputs without performing inference or learning."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import file_hash, save_json
from ragsense.evaluation.handpicked import frozen_index, protected_config, settings
from ragsense.evaluation.retrieval import classification_metrics


def main():
    cfg = settings(ROOT / "AI_system/configs/handpicked_v2.json")
    run, catalog, audit = protected_config(cfg)
    out = ROOT / cfg["output_root"]
    development = json.loads((out / "development_extraction.json").read_text())
    assert development["status"] == "complete" and development["failures"] == 0
    result = {
        "version": run["version"],
        "feature_protocol": run["feature_protocol"],
        "development": development,
        "external_source_assets": len(audit["assets"]),
        "source_overlap_candidate_pairs": len(audit["cross_source_candidate_pairs"]),
        "excluded_groups": len(catalog.excluded_groups),
        "artist_scope_correction": audit["artist_scope_correction"],
        "experiments": {},
    }
    for experiment in ["primary", "combined"]:
        index, choice = frozen_index(run, experiment)
        target = out / experiment
        report = json.loads((target / "report.json").read_text())
        assert json.loads((target / "COMPLETE").read_text())[
            "report_sha256"
        ] == file_hash(target / "report.json")
        assets = []
        for asset in audit["assets"]:
            p = target / (asset["inventory_id"] + ".json")
            row = json.loads(p.read_text())
            assert (
                row["truth"] == asset["truth"]
                and row["prediction_uses_ground_truth"] is False
            )
            assert (
                row["index_identity"] == index.manifest["build_identity"]
                and row["k"] == choice["k"]
            )
            assert p.with_suffix(".png").stat().st_size > 1000
            assets.append(row)
        assert classification_metrics(assets) == report["file_metrics"]
        assert sum(len(r["windows"]) for r in assets) == report["windows"]
        assert len(assets) == report["files"] == 20
        assert (
            sum(1 for _ in csv.DictReader((target / "window_scores.csv").open()))
            == report["windows"]
        )
        assert (target / "confusion_songs.png").stat().st_size > 1000
        assert all(
            r["split"] == "train"
            and r["fit_eligible"]
            and r["evidence_group"] not in catalog.excluded_groups
            for r in index.references
        )
        validation = json.loads(
            (
                ROOT / run["output_root"] / experiment / "validation_report.json"
            ).read_text()
        )
        chosen = validation["results"][str(choice["k"])]
        assert all(
            catalog.allowed(catalog.records[a["inventory_id"]])
            for a in chosen["assets"]
        )
        result["experiments"][experiment] = {
            "references": len(index.references),
            "classes": len(index.labels),
            "selected_k": choice["k"],
            "internal_metrics": chosen["metrics"],
            "internal_bootstrap": chosen["bootstrap"],
            "external": report,
            "failed_windows": sum(r["failed_windows"] for r in assets),
            "per_file_plots": len(assets),
            "index_identity": index.manifest["build_identity"],
        }
    save_json(ROOT / "play_tmp/records/full_retrieval_run.json", result)
    print(
        json.dumps(
            {
                e: {
                    "references": v["references"],
                    "classes": v["classes"],
                    "k": v["selected_k"],
                    "internal_accuracy": v["internal_metrics"]["accuracy"],
                    "external_accuracy": v["external"]["file_metrics"]["accuracy"],
                    "external_top3": v["external"]["file_metrics"]["top3_label_recall"],
                    "failed_windows": v["failed_windows"],
                }
                for e, v in result["experiments"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
