"""Group-level retrieval evaluation; validation selection is separate from final tests."""

import argparse
import json
import time
from collections import Counter, defaultdict

import numpy as np
from ragsense.common import ROOT, digest, file_hash, save_json
from ragsense.features.catalog import Catalog, load_settings
from ragsense.retrieval.index import ExactIndex
from ragsense.retrieval.query import aggregate, search_many, summarise_neighbors


def classification_metrics(units, labels=None):
    if not units:
        return {"status": "unavailable_no_known_groups", "groups": 0}
    truth = [u["truth"] for u in units]
    predicted = [
        u["ranking"][0]["concept_id"] if u["ranking"] else "__no_prediction__"
        for u in units
    ]
    supported = sorted(labels if labels is not None else set(truth))
    per_class = {}
    for label in supported:
        tp = sum(
            t == label and p == label for t, p in zip(truth, predicted, strict=True)
        )
        fp = sum(
            t != label and p == label for t, p in zip(truth, predicted, strict=True)
        )
        fn = sum(
            t == label and p != label for t, p in zip(truth, predicted, strict=True)
        )
        per_class[label] = {
            "support": truth.count(label),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
        }
    return {
        "status": "ok",
        "groups": len(units),
        "accuracy": sum(t == p for t, p in zip(truth, predicted, strict=True))
        / len(truth),
        "top3_label_recall": sum(
            u["truth"] in [x["concept_id"] for x in u["ranking"][:3]] for u in units
        )
        / len(units),
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        "balanced_accuracy": float(np.mean([v["recall"] for v in per_class.values()])),
        "no_prediction_groups": predicted.count("__no_prediction__"),
        "per_class": per_class,
        "confusion": [
            {"truth": t, "predicted": p, "count": n}
            for (t, p), n in sorted(Counter(zip(truth, predicted, strict=True)).items())
        ],
        "macro_definition": "Mean over labels with truth support in original known-query groups",
    }


def unique_duration(windows):
    end = 0.0
    duration = 0.0
    for r in sorted(
        (r for r in windows if r.get("ranking")), key=lambda r: r["start_s"]
    ):
        duration += max(0.0, r["end_s"] - max(end, r["start_s"]))
        end = max(end, r["end_s"])
    return duration


def score_queries(index, catalog, chunks, k_values):
    maximum = max(k_values)
    window_results = {}
    batch_size = catalog.settings["query_batch_size"]
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = []
        queries = []
        valid = []
        for chunk in batch:
            vector, info = catalog.read(chunk)
            key = (chunk["inventory_id"], chunk["chronological_index"])
            if vector is None:
                window_results[key] = {
                    "status": "insufficient_audio",
                    "reason": info["reason"],
                    "references": [],
                    "ranking": [],
                }
            else:
                valid.append(key)
                vectors.append(vector)
                queries.append(
                    catalog.reference(chunk, info, index.manifest["experiment"])
                )
        for key, result in zip(
            valid,
            search_many(index, vectors, queries, maximum, batch_size),
            strict=True,
        ):
            window_results[key] = result
    reports = {}
    for k in k_values:
        by_asset = defaultdict(list)
        for chunk in chunks:
            r = window_results[(chunk["inventory_id"], chunk["chronological_index"])]
            result = summarise_neighbors(r["references"], index.labels, k)
            if r["status"] == "insufficient_audio":
                result.update(status=r["status"], reason=r["reason"])
            result.update(
                start_s=chunk["start_s"],
                end_s=chunk["end_s"],
                valid_duration_s=chunk["valid_duration_s"],
            )
            by_asset[chunk["inventory_id"]].append(result)
        assets = []
        groups = defaultdict(list)
        for asset, windows in by_asset.items():
            source = catalog.records[asset]
            label = source["final_label"]
            truth = label["concept_id"] if label else None
            row = aggregate(windows, index.labels)
            row.update(
                inventory_id=asset,
                evidence_group=source["leakage_group"],
                parent_recording_id=source["parent_recording_id"],
                truth=truth,
                evaluation_scope=source[
                    index.manifest["experiment"] + "_evaluation_scope"
                ],
                unique_covered_duration_s=unique_duration(windows),
                windows=windows,
            )
            row["retrieval_label_recall"] = float(
                np.mean(
                    [
                        any(r["label_id"] == truth for r in w["references"])
                        for w in windows
                    ]
                )
            )
            row["reciprocal_rank"] = float(
                np.mean(
                    [
                        next(
                            (
                                1 / (j + 1)
                                for j, r in enumerate(w["references"])
                                if r["label_id"] == truth
                            ),
                            0,
                        )
                        for w in windows
                    ]
                )
            )
            assets.append(row)
            groups[source["leakage_group"]].append(row)
        units = []
        for group, rows in groups.items():
            if (
                len({r["truth"] for r in rows}) != 1
                or len({r["evaluation_scope"] for r in rows}) != 1
            ):
                raise ValueError(
                    "Conflicting annotations/scopes within an evaluation evidence group"
                )
            combined = aggregate(
                [
                    dict(r, valid_duration_s=r["unique_covered_duration_s"])
                    for r in rows
                ],
                index.labels,
            )
            combined.update(
                evidence_group=group,
                truth=rows[0]["truth"],
                evaluation_scope=rows[0]["evaluation_scope"],
                asset_ids=[r["inventory_id"] for r in rows],
                retrieval_label_recall=float(
                    np.mean([r["retrieval_label_recall"] for r in rows])
                ),
                reciprocal_rank=float(np.mean([r["reciprocal_rank"] for r in rows])),
            )
            units.append(combined)
        known = [u for u in units if u["evaluation_scope"] == "known"]
        metric = classification_metrics(known)
        metric.update(
            retrieval_label_recall_at_k=float(
                np.mean([u["retrieval_label_recall"] for u in known])
            )
            if known
            else None,
            mean_reciprocal_rank=float(np.mean([u["reciprocal_rank"] for u in known]))
            if known
            else None,
        )
        references = [r for a in assets for w in a["windows"] for r in w["references"]]
        reports[str(k)] = {
            "metrics": metric,
            "assets": assets,
            "groups": units,
            "query_windows": len(chunks),
            "usable_windows": sum(
                bool(w["ranking"]) for a in assets for w in a["windows"]
            ),
            "known_assets": sum(a["evaluation_scope"] == "known" for a in assets),
            "unseen_groups": sum(u["evaluation_scope"] != "known" for u in units),
            "known_artist_diversity": len(
                {r["artist"]["mbid"] for r in references if r.get("artist")}
            ),
            "reference_hits_missing_artist": sum(
                not r.get("artist") for r in references
            ),
        }
    return reports


def uncertainty(units, cfg):
    if len(units) < cfg["minimum_bootstrap_groups"] or cfg["bootstrap_samples"] <= 0:
        return {"status": "unavailable_insufficient_groups", "groups": len(units)}
    rng = np.random.default_rng(cfg["seed"])
    labels = sorted({u["truth"] for u in units})
    samples = []
    for _ in range(cfg["bootstrap_samples"]):
        resampled = [units[i] for i in rng.integers(0, len(units), len(units))]
        m = classification_metrics(resampled, labels)
        samples.append([m["accuracy"], m["macro_f1"], m["balanced_accuracy"]])
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "status": "ok",
        "method": "percentile bootstrap of duplicate-linked parent groups; fixed original class set",
        "intervals_95": {
            key: [float(bounds[0, j]), float(bounds[1, j])]
            for j, key in enumerate(["accuracy", "macro_f1", "balanced_accuracy"])
        },
    }


def baseline_metrics(index, known, cfg):
    parents = {r["evidence_group"]: r["label_id"] for r in index.references}
    counts = Counter(parents.values())
    majority = min(counts, key=lambda c: (-counts[c], c))
    labels = sorted(index.labels)
    rng = np.random.default_rng(cfg["seed"])

    def with_predictions(predictions):
        return classification_metrics(
            [
                dict(u, ranking=[{"concept_id": p, "support": 1.0}])
                for u, p in zip(known, predictions, strict=True)
            ]
        )

    return {
        "majority": with_predictions([majority] * len(known)),
        "uniform_random": with_predictions(rng.choice(labels, len(known)).tolist()),
        "definition": "One prediction per known duplicate-linked parent group; majority counts reference evidence groups, not windows",
    }


def evaluate(
    settings,
    experiment,
    split="validation",
    final=False,
    freeze=False,
    selected_keys=None,
):
    if split != "validation" and not final:
        raise ValueError(
            "Heldout evaluation requires --final and a frozen validation choice"
        )
    if freeze and split != "validation":
        raise ValueError("Only validation can select k")
    catalog = Catalog(settings)
    base = ROOT / settings["output_root"] / experiment
    index = ExactIndex.load(
        base / ("smoke_index" if selected_keys is not None else "index")
    )
    if (
        index.manifest["feature_protocol"] != settings["feature_protocol"]
        or index.manifest["stage_chunk_sha256"] != catalog.report["chunk_index_sha256"]
    ):
        raise ValueError("Index/feature/stage identity mismatch")
    if index.manifest["experiment"] != experiment:
        raise ValueError("Wrong experiment index")
    choice_path = base / "selection.json"
    code_identity = digest(
        {
            "query": file_hash(ROOT / "AI_system/src/ragsense/retrieval/query.py"),
            "evaluation": file_hash(__file__),
        }
    )
    target = base / (
        "smoke_validation.json" if selected_keys is not None else split + "_report.json"
    )
    if selected_keys is None and split == "validation" and choice_path.exists():
        raise ValueError(
            "Validation choice already frozen; use a new experiment version"
        )
    if final and target.exists():
        raise ValueError(
            "Final report exists; do not overwrite or tune on test results"
        )
    if freeze and (selected_keys is not None or index.manifest["scope"] != "full"):
        raise ValueError("Cannot freeze a smoke selection")
    k_values = settings["k_candidates"]
    if final:
        choice = json.loads(choice_path.read_text())
        if choice["index_identity"] != index.manifest["build_identity"] or choice[
            "settings_hash"
        ] != digest(settings):
            raise ValueError("Frozen selection/index/config mismatch")
        if choice["code_identity"] != code_identity:
            raise ValueError("Frozen scoring/evaluation implementation changed")
        if (
            file_hash(base / "validation_report.json")
            != choice["validation_report_sha256"]
        ):
            raise ValueError("Frozen validation report changed")
        if split not in {
            "test",
            "external_test",
            "ood_test",
            "ood_validation",
            "ood_validation_test_reserved",
        }:
            raise ValueError("Unsupported evaluation split")
        k_values = [choice["k"]]
    chunks = [
        c
        for c in catalog.chunks
        if c[experiment + "_split"] == split
        and catalog.allowed(catalog.records[c["inventory_id"]])
    ]
    if selected_keys is not None:
        chunks = [
            c
            for c in chunks
            if (c["inventory_id"], c["chronological_index"]) in selected_keys
        ]
        if len(chunks) != len(selected_keys):
            raise ValueError("Smoke queries not in requested split")
    if not chunks:
        raise ValueError("No query chunks in split")
    started = time.perf_counter()
    reports = score_queries(index, catalog, chunks, k_values)
    for report in reports.values():
        known = [u for u in report["groups"] if u["evaluation_scope"] == "known"]
        report["bootstrap"] = uncertainty(known, settings)
        report["baselines"] = baseline_metrics(index, known, settings)
        report["source_slices"] = {
            s: classification_metrics(
                [
                    dict(a)
                    for a in report["assets"]
                    if a["evaluation_scope"] == "known"
                    and catalog.records[a["inventory_id"]]["source_dataset"] == s
                ]
            )
            for s in {
                catalog.records[a["inventory_id"]]["source_dataset"]
                for a in report["assets"]
            }
        }
    result = {
        "experiment": experiment,
        "split": split,
        "scope": index.manifest["scope"],
        "index_identity": index.manifest["build_identity"],
        "feature_protocol": settings["feature_protocol"],
        "settings_hash": digest(settings),
        "code_identity": code_identity,
        "seconds": time.perf_counter() - started,
        "results": reports,
        "limitations": [
            "Comparative retrieval, no calibrated unknown rejection",
            "HF artists unknown in combined experiment",
            "Duplicate-linked parent groups are not proven independent performers",
            "Primary strict known test has one recording",
            "HF source offsets unknown; group aggregation does not reconstruct full-song chronology",
        ],
    }
    save_json(target, result)
    if freeze:
        if selected_keys is not None or index.manifest["scope"] != "full":
            raise ValueError("Cannot freeze a smoke selection")
        available = [
            int(k) for k, v in reports.items() if v["metrics"]["status"] == "ok"
        ]
        if not available:
            raise ValueError("No known validation groups for selection")
        selected = max(
            available,
            key=lambda k: (
                reports[str(k)]["metrics"]["macro_f1"],
                reports[str(k)]["metrics"]["balanced_accuracy"],
                -k,
            ),
        )
        choice = {
            "k": selected,
            "index_identity": index.manifest["build_identity"],
            "settings_hash": digest(settings),
            "code_identity": code_identity,
            "validation_report_sha256": file_hash(target),
        }
        if choice_path.exists() and json.loads(choice_path.read_text()) != choice:
            raise ValueError("Selection already frozen; use a new experiment version")
        save_json(choice_path, choice)
    return result, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--experiment", choices=["primary", "combined"], required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result, path = evaluate(
        load_settings(args.config), args.experiment, args.split, args.final, args.freeze
    )
    print(
        json.dumps(
            {
                "report_path": str(path),
                "metrics": {k: r["metrics"] for k, r in result["results"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
