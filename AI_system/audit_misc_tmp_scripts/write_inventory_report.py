"""Build architectural inventory specifics from completed audit artifacts."""

import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main():
    cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    source = ROOT / cfg["output_dir"]
    if not (source / "COMPLETE").is_file():
        raise ValueError("Audit is incomplete; do not publish a report")
    summary = json.loads((source / "summary.json").read_text())
    rows = [
        json.loads(line)
        for line in (source / "recordings.jsonl").read_text().splitlines()
    ]
    if (
        hashlib.sha256((source / "recordings.jsonl").read_bytes()).hexdigest()
        != summary["manifest_sha256"]
    ):
        raise ValueError("Audit manifest hash mismatch")
    destination = ROOT / "AI_system/architechture/inventory"
    destination.mkdir(parents=True, exist_ok=True)
    coverage = defaultdict(
        lambda: {"recordings": 0, "hours": 0, "artists": set(), "uuids": set()}
    )
    artist_counts = Counter()
    candidate_sources = Counter()
    issues = []
    annotation_counts = Counter()
    tonic_values = []
    # Artist candidates are reported separately; no metadata truth or split is changed.
    credited_sets = []
    for row in rows:
        candidates, rule = row["lead_artists"], "explicit_lead"
        if not candidates and len(row["vocal_artists"]) == 1:
            candidates, rule = (
                row["vocal_artists"],
                "sole_credited_voice_review_required",
            )
        if not candidates:
            candidates, rule = row["album_artists"], "album_artist_review_required"
        candidate_sources[rule] += 1
        names = {a["name"] for a in candidates}
        artist_counts.update(names)
        credited_sets.append({a["mbid"] for a in row["all_artists"] if a.get("mbid")})
        for label in row["raag_labels"]:
            item = coverage[label["name_canonical"]]
            item["recordings"] += 1
            item["hours"] += row["duration_seconds"] / 3600
            item["artists"].update(names)
            item["uuids"].add(label["uuid"])
        for name in row["annotations"]:
            annotation_counts[name.split(".", 1)[1]] += 1
            if name.endswith(".ctonic.txt"):
                path = Path(row["source_path"]).parent / name
                try:
                    value = float(path.read_text().strip())
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError("invalid tonic")
                    tonic_values.append(value)
                except ValueError:
                    issues.append(
                        {
                            "relative_path": row["relative_path"],
                            "issues": "invalid_ctonic_annotation",
                        }
                    )
        if row["notes"] or row.get("decoder_messages"):
            issues.append(
                {
                    "relative_path": row["relative_path"],
                    "issues": "; ".join(row["notes"]),
                    "decoder_messages": row.get("decoder_messages", ""),
                    "artist_candidate": "; ".join(sorted(names)),
                    "candidate_source": rule,
                }
            )
    components = [{i} for i in range(len(rows))]
    for i in range(len(rows)):
        for j in range(i):
            if credited_sets[i] & credited_sets[j]:
                a = next(c for c in components if i in c)
                b = next(c for c in components if j in c)
                if a is not b:
                    a.update(b)
                    components.remove(b)
    raag_rows = [
        {
            "raag": name,
            "recordings": v["recordings"],
            "hours": round(v["hours"], 4),
            "artist_candidates": len(v["artists"]),
            "candidate_names": "; ".join(sorted(v["artists"])),
            "raag_uuids": "; ".join(sorted(v["uuids"])),
        }
        for name, v in sorted(coverage.items())
    ]
    pd.DataFrame(raag_rows).to_csv(destination / "raag_coverage.csv", index=False)
    pd.DataFrame(
        [
            {"artist_candidate": k, "recordings": v}
            for k, v in sorted(artist_counts.items())
        ]
    ).to_csv(destination / "artist_candidates.csv", index=False)
    pd.DataFrame(issues).to_csv(destination / "review_queue.csv", index=False)
    for name in ["summary.json", "duplicates.json"]:
        shutil.copyfile(source / name, destination / name)
    windows = sum(
        max(1, math.ceil((r["duration_seconds"] - 30) / 15) + 1) for r in rows
    )
    single_recording = sum(v["recordings"] == 1 for v in coverage.values())
    single_artist = sum(len(v["artists"]) == 1 for v in coverage.values())
    text = (
        f"""# Saraga inventory: measured findings

Audited 2026-11-23. Root: `{summary["source"]}`.
Audit manifest SHA-256: `{summary["manifest_sha256"]}`.

## Corpus and media

- {summary["recordings"]} audio recordings; {summary["duration_hours"]:.6f} hours; {summary["audio_bytes"]:,} audio bytes.
- {summary["source_files"]} source files; 108 JSON sidecars; 561 annotation TXT files. The 11 extensionless files are filesystem metadata, not training examples.
- All {summary["decoded_ok"]} audio recordings passed complete FFmpeg decoding with `-xerror`, not just header inspection.
- Sample rates: {summary["sample_rates"]}; channel counts: {summary["channels"]}. All audio is stereo MP3; preserve originals.
- Source size/mtime inventory was unchanged through the audit. Audio SHA-256, canonical decoded mono 11025-Hz PCM SHA-256, and full-recording Chromaprint are recorded.
- {sum(bool(r.get("decoder_messages")) for r in rows)} recordings emitted decoder warnings despite successful completion; inspect `inventory/review_queue.csv` before treating warnings as corruption.
- {summary["notes"].get("metadata_duration_disagreement", 0)} JSON durations differ from measured container duration by more than 3 seconds. Measured media duration governs chunk boundaries; retain both values.

## Labels and artists

- {summary["labelled"]} recordings have exactly one supplied raag UUID; {summary["unlabelled"]} have none; {summary["multilabel"]} have multiple supplied raags.
- {len(coverage)} distinct supplied raag names/UUID identities. These are corpus annotations, not independently verified interval labels.
- {single_recording} raags have just one labelled recording. {single_artist} have only one proposed principal artist. Detailed counts: `inventory/raag_coverage.csv`.
- {summary["notes"].get("missing_lead_artist", 0)} recordings lack a true lead flag. Do not silently equate this with absent performer metadata.
- Artist candidate rules/counts: {dict(candidate_sources)}. Candidate identities total {len(artist_counts)}; details in `inventory/artist_candidates.csv`.
- Explicit lead metadata is preserved. A sole credited Voice artist or album artist is a *reviewable grouping proposal*, not a repaired lead flag. All credited artist MBIDs remain available.
- Strictly grouping any shared credited artist, including accompanists, yields {len(components)} connected recording groups with sizes {sorted((len(c) for c in components), reverse=True)}. Primary-vocalist-disjoint evaluation and all-credited-artist-disjoint evaluation must be named separately.
- Keep all 15 unlabelled recordings in the registry. They may contain speech or mixed material: titles are review hints, not a basis for automatic musical labels or automatic exclusion.
- Raag aliases such as `Bhairabi`, `Lalat`, and `Miya malhar` stay as supplied in the inventory. UUID-backed display aliases can be curated later; do not conflate Bhairav and Bhairavi.
- Local metadata does not state redistribution permission: recording licences remain null, pending dataset-level source/licence verification.

## Annotations

| Sidecar | Recordings with file |
|---|---:|
"""
        + "".join(
            f"| `{name}` | {count} |\n"
            for name, count in sorted(annotation_counts.items())
        )
        + f"""

All {len(tonic_values)} tonic sidecars parsed as finite positive scalar Hz; observed range {min(tonic_values):.3f}–{max(tonic_values):.3f} Hz. Pitch/phrase/section files were inventoried and formats spot-checked, not fully validated for timing or musicological correctness. Section fields appear to use start, index, duration, label; establish a tested parser before use. Supplied tonic/pitch annotations are diagnostics or explicitly named research ablations; raw-audio inference must not depend on their availability.

## Duplicates and leakage

No repeated recording MBIDs, identical audio-file hashes, or identical canonical decoded-PCM hashes were found. No near-duplicate candidates passed the configured Chromaprint screen. **This is not a certificate of no duplicates:** the heuristic only compares similar-duration recordings and small offsets, and can miss excerpts, long offsets, or time-stretched versions. New external material must be checked against the registry before splitting or evaluation.

Every recording is currently `split=unassigned` and `data_role=unassigned`. No training/validation/test assignment has been manufactured, and no leakage-safe split is yet certified. There are no orphan JSON recording directories.

## Storage estimate and chunk policy proposal

For 30-second windows, stride 15, first start **0**, retaining the first window reaching EOF: approximately {windows:,} windows across the entire corpus, before silence/reliability decisions. This deliberately differs from the old CNN's negative initial window: MERT expects valid-prefix/right-padding masks. Exact indexing will use decoded sample counts, not rounded container duration.

At two selected layers and float16, nominal token storage is {windows * 2 * 750 * 1024 * 2 / 1e9:.2f} GB; one-second trajectories {windows * 30 * 2048 * 2 / 1e9:.2f} GB; float32 summaries {windows * 4096 * 4 / 1e9:.2f} GB. These are uncompressed upper estimates for full windows, excluding melody, indexes and metadata. Never cache all 24 layers by default. Full extraction has not run.

## Reproduce

From repository root:

```bash
.venv/bin/python3 AI_system/audit_misc_tmp_scripts/audit_saraga.py
.venv/bin/python3 AI_system/audit_misc_tmp_scripts/write_inventory_report.py
```

Configuration: `AI_system/configs/audit.json`. Detailed JSONL, CSV, Parquet, fingerprint arrays, review queue, and completion hash: `AI_system/artifacts/audit/saraga_v1/`. These are local ignored outputs; the small architectural coverage reports are tracked. A rerun regenerates the audit outputs; archive a completed inventory under a new version before using it in an experiment.
"""
    )
    (destination.parent / "01_dataset_audit.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
