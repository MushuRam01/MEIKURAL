"""Read-only architecture audit; annotations/features are inspected on training assets only."""

import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.common import file_hash, save_json
from ragsense.evaluation.handpicked import protected_config, settings
from ragsense.music.annotations import parse_interval


def class_support(records):
    by = defaultdict(list)
    for row in records:
        if row["final_label"]:
            by[row["final_label"]["concept_id"]].append(row)
    return [
        {
            "concept_id": c,
            "name": rows[0]["final_label"]["name_canonical"],
            "assets": len(rows),
            "evidence_groups": len({r["leakage_group"] for r in rows}),
            "known_principal_artists": len(
                {
                    r["principal_artist"]["mbid"]
                    for r in rows
                    if r.get("principal_artist") and r["principal_artist"].get("mbid")
                }
            ),
            "unknown_principal_assets": sum(
                not r.get("principal_artist") for r in rows
            ),
        }
        for c, rows in sorted(by.items())
    ]


def main():
    import numpy as np

    run, catalog, _protection = protected_config(
        settings(ROOT / "AI_system/configs/handpicked_v2.json")
    )
    records = list(catalog.records.values())
    saraga = [r for r in records if r["source_dataset"] == "saraga_hindustani_1.5"]
    train = [r for r in records if r["combined_fit_eligible"] and catalog.allowed(r)]
    saraga_train = [
        r for r in saraga if r["primary_fit_eligible"] and catalog.allowed(r)
    ]
    classes = {
        "all_saraga": class_support(saraga),
        "primary_training": class_support(saraga_train),
        "combined_training": class_support(train),
    }
    totals = {}
    for scope, rows in classes.items():
        totals[scope] = {
            "concepts": len(rows),
            "single_evidence_group_classes": sum(
                r["evidence_groups"] == 1 for r in rows
            ),
            "classes_at_least_two_known_principals": sum(
                r["known_principal_artists"] >= 2 for r in rows
            ),
            "classes_at_least_three_known_principals": sum(
                r["known_principal_artists"] >= 3 for r in rows
            ),
            "classes_no_known_principal": sum(
                r["known_principal_artists"] == 0 for r in rows
            ),
        }
    available = {
        scope: dict(
            Counter(
                key.split(".")[-2] for r in rows for key in r.get("annotations", {})
            )
        )
        for scope, rows in [
            ("all_saraga_metadata_only", saraga),
            ("approved_saraga_training", saraga_train),
        ]
    }
    annotation_rows = []
    for r in saraga_train:
        for suffix, delimiter in [
            ("mphrases-manual.txt", "\t"),
            ("sections-manual-p.txt", ","),
        ]:
            for path in sorted(Path(r["source_path"]).parent.glob("*." + suffix)):
                row = {
                    "inventory_id": r["inventory_id"],
                    "concept_id": r["final_label"]["concept_id"],
                    "kind": suffix,
                    "path": str(path.relative_to(ROOT)),
                    "sha256": file_hash(path),
                    "rows": 0,
                    "flags": Counter(),
                    "flag_review_counts": Counter(),
                    "issues": [],
                    "duration_sum_s": 0.0,
                }
                for line_number, line in enumerate(path.read_text().splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        start, flag, duration, label = parse_interval(line, delimiter)
                        if start + duration > r["duration_seconds"] + 2:
                            raise ValueError(
                                "Interval beyond audio duration plus two-second audit tolerance"
                            )
                        if suffix.startswith("mphrases") and flag not in (1, 2):
                            row["flag_review_counts"][format(flag, "g")] += 1
                        if not label:
                            raise ValueError("Missing label")
                        row["rows"] += 1
                        row["flags"][format(flag, "g")] += 1
                        row["duration_sum_s"] += duration
                    except (ValueError, IndexError) as e:
                        row["issues"].append({"line": line_number, "reason": str(e)})
                row["flags"] = dict(row["flags"])
                row["flag_review_counts"] = dict(row["flag_review_counts"])
                annotation_rows.append(row)
    # One midpoint window per approved Saraga training asset; no validation/test features read.
    chunks = defaultdict(list)
    for c in catalog.chunks:
        if c["primary_split"] == "train" and catalog.allowed(
            catalog.records[c["inventory_id"]]
        ):
            chunks[c["inventory_id"]].append(c)
    vectors = []
    identities = []
    for r in saraga_train:
        rows = chunks[r["inventory_id"]]
        z, _info = catalog.read(rows[len(rows) // 2])
        if z is not None:
            vectors.append(z)
            identities.append(r)
    similarity = defaultdict(list)
    for i, j in itertools.combinations(range(len(vectors)), 2):
        a, b = identities[i], identities[j]
        score = float(vectors[i] @ vectors[j])
        same_label = a["final_label"]["concept_id"] == b["final_label"]["concept_id"]
        same_artist = a["principal_artist"]["mbid"] == b["principal_artist"]["mbid"]
        similarity["same_label" if same_label else "different_label"].append(score)
        similarity["same_principal" if same_artist else "different_principal"].append(
            score
        )
    stats = {
        k: {
            "pairs": len(v),
            "median": float(np.median(v)),
            "p10": float(np.quantile(v, 0.1)),
            "p90": float(np.quantile(v, 0.9)),
        }
        for k, v in similarity.items()
        if v
    }
    source_stats = {}
    for source in sorted({r["source_dataset"] for r in records}):
        rows = [r for r in records if r["source_dataset"] == source]
        durations = [r["duration_seconds"] for r in rows]
        source_stats[source] = {
            "assets": len(rows),
            "parents": len({r["parent_recording_id"] for r in rows}),
            "evidence_groups": len({r["leakage_group"] for r in rows}),
            "hours": sum(durations) / 3600,
            "median_duration_s": float(np.median(durations)),
            "unknown_principal_assets": sum(
                not r.get("principal_artist") for r in rows
            ),
            "null_asset_licenses": sum(r.get("license") is None for r in rows),
        }
    phrase = [r for r in annotation_rows if r["kind"].startswith("mphrases")]
    result = {
        "version": "architecture_readiness_v1",
        "stage_recordings_sha256": catalog.report["recordings_sha256"],
        "feature_protocol": run["feature_protocol"],
        "protection": run["protection"],
        "sources": source_stats,
        "class_support_summary": totals,
        "class_support": classes,
        "annotation_availability": available,
        "training_annotation_checks": annotation_rows,
        "training_phrase_totals": {
            "files": len(phrase),
            "annotated_instances": sum(r["rows"] for r in phrase),
            "flag_2_instances": sum(r["flags"].get("2", 0) for r in phrase),
            "represented_concepts": len({r["concept_id"] for r in phrase}),
            "issue_count": sum(len(r["issues"]) for r in phrase),
            "undocumented_flag_counts": dict(
                sum((Counter(r["flag_review_counts"]) for r in phrase), Counter())
            ),
        },
        "training_embedding_diagnostic": {
            "assets": len(vectors),
            "selection": "one midpoint window per approved Saraga train asset",
            "pair_statistics": stats,
            "limits": "Descriptive, confounded pair comparisons; not accuracy or causal attribution",
        },
        "limits": [
            "No raw audio decoded, no encoder run, no training or new evaluation",
            "Held-out annotations inventoried by metadata only; contents not read",
            "Pitch/tonic sidecars are derived estimates, not expert ground truth",
            "Existing protected split roles unchanged; audit does not approve future resplitting",
        ],
    }
    output = ROOT / "AI_system/artifacts/architecture_review/readiness_v1.json"
    save_json(output, result)
    tracked = dict(result)
    tracked.pop("training_annotation_checks")
    save_json(ROOT / "AI_system/architechture/architecture_readiness_v1.json", tracked)
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "sources",
                    "class_support_summary",
                    "annotation_availability",
                    "training_phrase_totals",
                    "training_embedding_diagnostic",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
