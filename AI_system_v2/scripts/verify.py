"""Read-only fitted-artifact/role reconciliation; no acoustic accuracy claims."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "AI_system_v2/src"), str(ROOT / "AI_system/src")]
from meikural_v2.common import config, file_hash, output, read_rows
from meikural_v2.engine import Engine


def main():
    cfg = config()
    engine = Engine(cfg)
    base = output(cfg)
    roles = {}
    for r in read_rows(base / "recordings.jsonl"):
        roles.setdefault(r["evidence_group"], set()).add(r["role"])
    assert all(len(v) == 1 for v in roles.values()), "Group crosses roles"
    assert all(r["role"] == "train" for r in engine.references)
    assert all(
        engine.catalog.allowed(engine.catalog.records[r["inventory_id"]])
        for r in engine.references
    )
    external = {r["file_checksum"] for r in engine.external["assets"]}
    assert not external.intersection(r["file_checksum"] for r in engine.references)
    manifest = ROOT / cfg["development_manifest"]
    metadata = json.loads(manifest.read_text())
    assert file_hash(manifest.with_suffix(".npz")) == metadata["npz_sha256"]
    differences = [
        p
        for p, h in engine.model.meta["source_hashes"].items()
        if file_hash(ROOT / p) != h
    ]
    assert all(p.endswith("/visuals.py") for p in differences), (
        "Unexpected fitted-runtime source drift"
    )
    evaluation = json.loads((base / "evaluation/report.json").read_text())
    marker = json.loads((base / "evaluation/COMPLETE").read_text())
    assert marker["report_sha256"] == file_hash(base / "evaluation/report.json")
    assert evaluation["identity"]["release_sha256"] == file_hash(
        engine.base / "release.json"
    )
    print(
        json.dumps(
            {
                "version": cfg["version"],
                "roles_disjoint": True,
                "protected_checksums_excluded": True,
                "upstream_npz_verified": True,
                "fitted_payloads_and_snapshots_verified": True,
                "runtime_plot_only_differences": differences,
                "external_files": evaluation["files"],
                "top1": evaluation["top1"],
                "top3": evaluation["top3"],
                "scope": "Artifact/mechanics evidence, not independent musical correctness",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
