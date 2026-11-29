"""Remove only obsolete V3 smoke/pilot diagnostics; preserve shared feature caches."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "AI_system_v3/artifacts"


def eligible(name):
    return name.startswith(
        (
            "smoke_",
            "pilot_",
            "lora_check_",
            "readiness_",
            "lora_delivery",
            "lora_training",
        )
    ) or name in (
        "raag_v3_002_pilot",
        "raag_v3_002_pilot_all_known",
        "lora_delivery_probe",
        "diagnostics",
        "design_preview",
        "check_final_runtime.py",
        "delivery_002_checks.json",
        "delivery_002_checks.log",
        "delivery_002_final.json",
        "delivery_002_final.log",
        "delivery_002_frozen_source.log",
        "delivery_audit.json",
        "pipeline_002_plan.json",
        "preflight_002_final.json",
        "readiness.json",
        "resource_002_final.json",
        "task_stage_verification.log",
        "v3_002_preflight.json",
    )


def plan(root=ARTIFACTS):
    if root.is_symlink():
        raise ValueError("Refuse a symlink artifact root")
    result = []
    for path in sorted(root.iterdir()):
        if not eligible(path.name):
            continue
        if path.is_symlink():
            raise ValueError("Expected a real obsolete run directory")
        files = (
            [path]
            if path.is_file()
            else [p for p in path.rglob("*") if p.is_file() and not p.is_symlink()]
        )
        result.append(
            {
                "name": path.name,
                "kind": "file" if path.is_file() else "directory",
                "bytes": sum(p.stat().st_size for p in files),
                "files": len(files),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    rows = plan()
    report = {
        "runs": rows,
        "bytes": sum(r["bytes"] for r in rows),
        "executed": args.execute,
    }
    if args.execute:
        # Preserve scientific outcomes before removing bulky disposable weights.
        history = ROOT / "AI_system_v3/docs/history"
        history.mkdir(parents=True, exist_ok=True)
        old = ARTIFACTS / "raag_v3_002_pilot_all_known"
        if old.exists():
            summary = {
                "version": old.name,
                "removed_weights": True,
                "history": json.loads(
                    (old / "models/seed_2026/history.json").read_text()
                ),
                "evaluations": [],
            }
            for p in (old / "models/evaluation").glob("*.json"):
                v = json.loads(p.read_text())
                summary["evaluations"].append(
                    {
                        k: v[k]
                        for k in (
                            "role",
                            "groups",
                            "top1",
                            "top3",
                            "prediction_counts",
                            "failures",
                        )
                    }
                )
            target = history / "pilot_002_outcome.json"
            text = json.dumps(summary, indent=2) + "\n"
            if target.exists() and target.read_text() != text:
                raise ValueError("Historical summary already differs")
            target.write_text(text)
        # Remove only disposable excerpt receipts; retain all admitted corpus features.
        inventory = (
            ROOT
            / json.loads((ROOT / "AI_system_v3/configs/system.json").read_text())[
                "source_inventory"
            ]
        )
        admitted = {
            json.loads(line)["file_checksum"]
            for line in inventory.read_text().splitlines()
            if line
        }
        excerpt_folders = []
        for p in (ARTIFACTS / "features_v2").rglob("*.json"):
            text = p.read_text()
            if any(str(ARTIFACTS / row["name"]) + "/" in text for row in rows):
                value = json.loads(text)
                source = value.get("source_path", "")
                if (
                    p.name == "receipt.json"
                    and value.get("checksum") not in admitted
                    and any(
                        source.startswith(str(ARTIFACTS / row["name"]) + "/")
                        for row in rows
                    )
                ):
                    excerpt_folders.append(p.parent)
                else:
                    raise ValueError(
                        "Retained shared cache depends on obsolete run: " + str(p)
                    )
        report["disposable_excerpt_caches"] = [
            str(p.relative_to(ARTIFACTS)) for p in excerpt_folders
        ]
        manifest = history / ("cleanup_" + str(time.time_ns()) + ".json")
        report["manifest"] = str(manifest.relative_to(ROOT))
        report["listing_sha256"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest()
        manifest.write_text(json.dumps(report, indent=2) + "\n")
        for path in excerpt_folders:
            if path.is_symlink() or not path.resolve().is_relative_to(
                (ARTIFACTS / "features_v2").resolve()
            ):
                raise ValueError("Unsafe excerpt cache target")
            shutil.rmtree(path)
        for row in rows:
            path = ARTIFACTS / row["name"]
            if path.is_symlink() or not eligible(path.name):
                raise ValueError("Cleanup target changed")
            if row["kind"] == "file":
                path.unlink()
            else:
                shutil.rmtree(path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
