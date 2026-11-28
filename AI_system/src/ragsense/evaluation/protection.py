"""Versioned external-validation exclusion overlay, independent of feature math."""

import json

from ragsense.common import ROOT, file_hash


def apply_protection(settings, report, records):
    selected = settings.get("protection")
    if not selected:
        return set()
    path = ROOT / selected["path"]
    if file_hash(path) != selected["sha256"]:
        raise ValueError("External protection manifest changed")
    data = json.loads(path.read_text())
    if data["stage_recordings_sha256"] != report["recordings_sha256"]:
        raise ValueError("Protection overlay belongs to a different stage")
    excluded = set(data["excluded_evidence_groups"])
    for experiment in ["primary", "combined"]:
        concepts = {
            r["final_label"]["concept_id"]
            for r in records.values()
            if r[experiment + "_fit_eligible"] and r["leakage_group"] not in excluded
        }
        for r in records.values():
            if (
                r[experiment + "_split"] in {"validation", "test", "external_test"}
                and r["final_label"]
            ):
                r[experiment + "_evaluation_scope"] = (
                    "known" if r["final_label"]["concept_id"] in concepts else "unseen"
                )
    return excluded
