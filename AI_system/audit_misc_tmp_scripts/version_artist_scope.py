"""Preserve the first run; quarantine confirmed artist-overlapping validation assets."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import digest, file_hash, save_json
from ragsense.evaluation.handpicked import protected_config, settings


def main():
    original = settings(ROOT / "AI_system/configs/handpicked.json")
    run, catalog, audit = protected_config(original)

    def artists(row):
        return {
            a["mbid"]
            for a in row.get("all_artists", []) + [row.get("principal_artist") or {}]
            if a.get("mbid")
        }

    training = set().union(
        *(
            artists(r)
            for r in catalog.records.values()
            if r["primary_fit_eligible"] and catalog.allowed(r)
        )
    )
    overlaps = [
        r
        for r in catalog.records.values()
        if r["primary_split"] == "validation" and artists(r) & training
    ]
    assert len(overlaps) == 2, (
        "Review changed artist-overlap population before versioning"
    )
    cfg = dict(
        original,
        version="handpicked_v2",
        output_root="AI_system/artifacts/handpicked/handpicked_v2",
        retrieval_run_config="AI_system/configs/retrieval_handpicked_v2.json",
    )
    target = ROOT / cfg["output_root"] / "protection.json"
    corrected = dict(
        audit,
        version="handpicked_v2",
        configuration_sha256=digest(cfg),
        prior_audit={
            "path": run["protection"]["path"],
            "sha256": run["protection"]["sha256"],
        },
        artist_scope_correction=[
            {
                "inventory_id": r["inventory_id"],
                "evidence_group": r["leakage_group"],
                "artist_ids": sorted(artists(r) & training),
                "reason": "principal artist occurs in training; expanded credits empty; quarantine validation group without moving it into training",
            }
            for r in overlaps
        ],
    )
    corrected["excluded_evidence_groups"] = sorted(
        set(audit["excluded_evidence_groups"]) | {r["leakage_group"] for r in overlaps}
    )
    if target.exists():
        assert json.loads(target.read_text()) == corrected
    else:
        save_json(target, corrected)
    new_run = dict(
        run,
        version="retrieval_handpicked_v2",
        output_root="AI_system/artifacts/retrieval/retrieval_handpicked_v2",
        protection={"path": str(target.relative_to(ROOT)), "sha256": file_hash(target)},
    )
    save_json(ROOT / cfg["retrieval_run_config"], new_run)
    save_json(ROOT / "AI_system/configs/handpicked_v2.json", cfg)
    print(
        json.dumps(
            {
                "version": cfg["version"],
                "quarantined_validation": len(overlaps),
                "total_excluded_groups": len(corrected["excluded_evidence_groups"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
