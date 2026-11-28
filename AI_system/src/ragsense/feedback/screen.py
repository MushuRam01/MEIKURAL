"""Conservative source/parent screening before an unregistered observation may learn."""

import json
import sys
from pathlib import Path

import numpy as np
from ragsense.common import ROOT, file_hash, save_json
from ragsense.evaluation.handpicked import (
    external_files_identity,
    inverted,
    tile_matches,
)


def screen(path, engine, folder):
    identity = engine.origin(path)
    if identity["protected"]:
        return dict(
            identity,
            status="protected",
            matches=[],
            reason="Known evaluation/calibration/quarantine source",
        )
    if identity["learning_eligibility"] == "existing_training_source":
        return dict(
            identity,
            status="existing_training",
            matches=[],
            reason="Already represented; duplicate observations cannot add independent support",
        )
    if (
        getattr(engine, "external", None)
        and external_files_identity(engine.external_cfg)
        != engine.external["external_listing_sha256"]
    ):
        return dict(
            identity,
            status="review_required",
            matches=[],
            reason="Protected external inventory changed; audit a new version before learning",
        )
    sys.path.insert(0, str(ROOT / "AI_system/audit_misc_tmp_scripts"))
    from audit_saraga import inspect_media
    from merge_sources import find_subclip

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fingerprints").mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    match_cfg = json.loads((ROOT / "AI_system/configs/merge_sources.json").read_text())
    row = inspect_media(
        Path(path),
        folder,
        cfg,
        {
            "inventory_id": "observation-" + identity["file_checksum"][:24],
            "notes": [],
            "decode_ok": False,
        },
    )
    if not row["decode_ok"] or not row.get("audio_fingerprint"):
        return dict(
            identity,
            status="review_required",
            matches=[],
            reason="Audio/fingerprint audit failed",
        )
    values = np.fromfile(row["audio_fingerprint"]["path"], dtype="<u4")
    if len(values) < match_cfg["fingerprint_minimum_frames"]:
        return dict(
            identity,
            status="review_required",
            matches=[],
            reason="Too little fingerprint evidence for automated learning admission",
        )
    records = (
        list(engine.catalog.records.values())
        + list((engine.external or {}).get("assets", []))
        + [
            dict(
                r,
                inventory_id="feedback-" + r["feedback_id"],
                combined_split="train",
                leakage_group=r["evidence_group"],
            )
            for r in getattr(engine, "extra_episodes", [])
        ]
    )
    references = []
    metadata = []
    for r in records:
        fp = r.get("audio_fingerprint")
        if not fp:
            continue
        if file_hash(ROOT / fp["path"]) != fp["sha256"]:
            raise ValueError("Reference fingerprint changed")
        references.append(np.fromfile(ROOT / fp["path"], dtype="<u4"))
        metadata.append(r)
    hits = tile_matches(
        values, references, inverted(references), match_cfg, 128, 64, find_subclip
    )
    matches = []
    protected = False
    groups = set()
    for hit in hits:
        r = metadata[hit["reference_index"]]
        blocked = (
            "combined_split" not in r
            or r["combined_split"] != "train"
            or not engine.catalog.allowed(r)
            or r.get("data_role") == "evaluation_only"
        )
        protected |= blocked
        group = r.get("leakage_group", r.get("evidence_group"))
        groups.add(group)
        matches.append(
            {
                "inventory_id": r["inventory_id"],
                "evidence_group": group,
                "protected": blocked,
                "experiment_split": r.get("combined_split"),
                "minimum_bit_error": hit["minimum_bit_error"],
                "matching_tiles": hit["tiles"],
            }
        )
    if protected:
        blocked_matches = [m for m in matches if m["protected"]]
        roles = sorted(
            {m["experiment_split"] or "external evaluation" for m in blocked_matches}
        )
        sources = ", ".join(dict.fromkeys(m["inventory_id"] for m in blocked_matches))
        reason = (
            f"Audio fingerprint matches {len(blocked_matches)} protected source excerpt(s) "
            f"in reserved role(s): {', '.join(roles)}. Matched sources: {sources}. "
            "This recording cannot train the model without contaminating evaluation. "
            "Keep the correction as a review record; use a separate learning recording."
        )
    elif len(groups) > 1:
        reason = (
            f"Audio fingerprint matches {len(groups)} different recording groups; "
            "resolve their identities before learning."
        )
    else:
        reason = "Conservative heuristic fingerprint screen; not certified independence"
    result = dict(
        identity,
        status="protected"
        if protected
        else "review_required"
        if len(groups) > 1
        else "screened_learning_candidate",
        matches=matches,
        evidence_group=next(iter(groups))
        if groups and not protected
        else identity["evidence_group"],
        reason=reason,
        audio_fingerprint=row["audio_fingerprint"],
    )
    save_json(folder / (identity["file_checksum"] + ".json"), result)
    return result
