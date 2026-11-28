"""Frozen external development evaluation, with every audio retained in the denominator."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from meikural_v2.common import file_hash, output, save_json
from meikural_v2.data import _extract
from meikural_v2.engine import Engine
from ragsense.evaluation.handpicked import external_files_identity, protected_config


def evaluate(cfg):
    engine = Engine(cfg)
    protected_config(engine.external_cfg)
    base = output(cfg) / "evaluation"
    base.mkdir(exist_ok=True)
    identity = {
        "release_sha256": file_hash(engine.base / "release.json"),
        "external_listing": external_files_identity(engine.external_cfg),
    }
    if (base / "COMPLETE").exists():
        marker = json.loads((base / "COMPLETE").read_text())
        if marker["identity"] != identity or marker["report_sha256"] != file_hash(
            base / "report.json"
        ):
            raise ValueError("Frozen evaluation differs")
        return json.loads((base / "report.json").read_text())
    save_json(base / "EVALUATION_STARTED", identity)
    assets = engine.external["assets"]
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        tasks = [pool.submit(_extract, (cfg, r)) for r in assets]
        for i, f in enumerate(as_completed(tasks), 1):
            print("External acoustic extraction", i, len(tasks), f.result(), flush=True)
    rows = []
    labels = engine.model.labels
    chunk_truth = []
    chunk_pred = []
    for asset in assets:
        result = engine.analyse(asset["source_path"])
        ranking = result["ranking"]
        truth = asset["truth"]
        prediction = ranking[0]["label_id"] if ranking else None
        row = {
            "audio": asset["relative_path"],
            "analysis_id": result["id"],
            "truth": truth,
            "truth_name": asset["truth_name"],
            "predicted": prediction,
            "predicted_name": ranking[0]["raag"] if ranking else None,
            "correct": prediction == truth,
            "top3_correct": truth in [r["label_id"] for r in ranking[:3]],
            "usable_windows": result["usable_windows"],
            "failed_windows": len(result["failed_windows"]),
            "decision": result["decision"]["status"],
        }
        rows.append(row)
        for w in result["windows"]:
            chunk_truth.append(truth)
            chunk_pred.append(labels[int(np.argmax(w["scores"]))])
        save_json(
            base / (asset["inventory_id"] + ".json"),
            dict(result, truth_name=asset["truth_name"]),
        )
        print("External result:", row, flush=True)
    by = Counter()
    hits = Counter()
    for r in rows:
        by[r["truth_name"]] += 1
        hits[r["truth_name"]] += int(r["correct"])
    report = {
        "identity": identity,
        "files": len(rows),
        "top1": sum(r["correct"] for r in rows) / len(rows),
        "top3": sum(r["top3_correct"] for r in rows) / len(rows),
        "macro_recall": float(np.mean([hits[k] / v for k, v in by.items()])),
        "per_class": {k: {"correct": hits[k], "total": v} for k, v in by.items()},
        "rows": rows,
        "chunk_accuracy": float(
            np.mean(np.asarray(chunk_truth) == np.asarray(chunk_pred))
        )
        if chunk_truth
        else None,
        "chunks": len(chunk_truth),
        "failed_windows": sum(r["failed_windows"] for r in rows),
        "selection": engine.release["metrics"]["selection"],
        "calibration": engine.release["metrics"]["calibration"],
        "limitations": [
            "Previously explored external development data, not blind testing",
            "Unknown HF artists prevent performer-disjoint claims",
            "No verified Bollywood, mixed-raag or universal unknown performance",
            "Overlapping chunks are correlated",
        ],
    }
    save_json(base / "report.json", report)
    confusion(rows, base / "confusion_songs.png")
    chunkrows = [
        {
            "truth_name": engine.model.names.get(t, t),
            "predicted_name": engine.model.names.get(p, p),
        }
        for t, p in zip(chunk_truth, chunk_pred)
    ]
    confusion(chunkrows, base / "confusion_chunks.png")
    save_json(
        base / "COMPLETE",
        {"identity": identity, "report_sha256": file_hash(base / "report.json")},
    )
    return report


def confusion(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(
        {r["truth_name"] for r in rows}
        | {r["predicted_name"] or "No prediction" for r in rows}
    )
    cm = np.zeros((len(names), len(names)), int)
    for r in rows:
        cm[
            names.index(r["truth_name"]),
            names.index(r["predicted_name"] or "No prediction"),
        ] += 1
    fig, ax = plt.subplots(
        figsize=(max(8, len(names) * 0.55), max(6, len(names) * 0.48)),
        layout="constrained",
    )
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=range(len(names)),
        yticks=range(len(names)),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted",
        ylabel="User-labelled truth",
        title=f"{len(rows)} samples — every class remains a candidate",
    )
    plt.setp(ax.get_xticklabels(), rotation=65, ha="right")
    for y, x in zip(*np.nonzero(cm)):
        ax.text(
            x,
            y,
            str(cm[y, x]),
            ha="center",
            va="center",
            color="white" if cm[y, x] > cm.max() * 0.5 else "black",
        )
    fig.savefig(path, dpi=140)
    plt.close(fig)
