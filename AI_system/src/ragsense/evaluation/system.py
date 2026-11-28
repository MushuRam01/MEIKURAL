"""External development assessment after model/selection/calibration are frozen."""

import csv
import json
from collections import Counter

from ragsense.common import ROOT, file_hash, save_json
from ragsense.evaluation.handpicked import protected_config
from ragsense.evaluation.retrieval import classification_metrics, uncertainty
from ragsense.inference.engine import Engine
from ragsense.inference.report import plot
from ragsense.runtime import output


def evaluate(cfg, experiment):
    engine = Engine(cfg, experiment)
    protected_config(engine.external_cfg)
    base = output(cfg, experiment) / "handpicked"
    base.mkdir(exist_ok=True)
    identity = {
        "model_sha256": file_hash(engine.base / "model.json"),
        "calibration_sha256": file_hash(engine.base / "calibration.json"),
        "external_audit_sha256": file_hash(
            ROOT / engine.external_cfg["output_root"] / "protection.json"
        ),
    }
    if (base / "COMPLETE").exists():
        marker = json.loads((base / "COMPLETE").read_text())
        if marker["identity"] != identity or marker["report_sha256"] != file_hash(
            base / "report.json"
        ):
            raise ValueError("Frozen system evaluation identity changed")
        return json.loads((base / "report.json").read_text())
    save_json(base / "EVALUATION_STARTED", identity)
    units = []
    rows = []
    for i, asset in enumerate(engine.external["assets"]):
        if file_hash(asset["source_path"]) != asset["file_checksum"]:
            raise ValueError("External source changed since audit")
        result = engine.analyse(asset["source_path"])
        result.update(truth=asset["truth"], truth_name=asset["truth_name"])
        save_json(base / (asset["inventory_id"] + ".json"), result)
        plot(result, base / (asset["inventory_id"] + ".png"))
        units.append(
            {
                "truth": asset["truth"],
                "evidence_group": asset["evidence_group"],
                "ranking": [dict(r, support=r["score"]) for r in result["ranking"]],
            }
        )
        rows.append(
            {
                "audio": asset["relative_path"],
                "truth": asset["truth_name"],
                "predicted": result["ranking"][0]["name"]
                if result["ranking"]
                else None,
                "state": result["decision"]["state"],
                "usable_windows": result["usable_windows"],
                "failed_windows": result["failed_windows"],
            }
        )
        print(
            f"{experiment} external {i + 1}/{len(engine.external['assets'])}: {rows[-1]}",
            flush=True,
        )
    accepted = [
        (u, r)
        for u, r in zip(units, rows, strict=True)
        if r["state"] == "supported_model_hypothesis"
    ]
    report = {
        "experiment": experiment,
        "identity": identity,
        "files": len(rows),
        "closed_set_file_metrics": classification_metrics(units),
        "group_bootstrap": uncertainty(units, engine.settings),
        "decision_counts": dict(Counter(r["state"] for r in rows)),
        "accepted_file_coverage": len(accepted) / len(rows) if rows else 0,
        "accepted_file_accuracy": sum(
            u["ranking"][0]["concept_id"] == u["truth"] for u, r in accepted
        )
        / len(accepted)
        if accepted
        else None,
        "failed_windows": sum(r["failed_windows"] for r in rows),
        "window_count": sum(r["usable_windows"] + r["failed_windows"] for r in rows),
        "rows": rows,
        "selection_metrics": engine.head.manifest["selection_metrics"],
        "calibration": engine.calibration,
        "limitations": [
            "Known-raag external development set previously explored; not a blind test",
            "No empirical external OOD rejection or real film-mixture accuracy measured",
            "Calibration threshold fit statistics are not independent evaluation",
            "Musical evidence not bulk extracted before independent pilot review",
        ],
    }
    save_json(base / "report.json", report)
    with (base / "songs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    confusion(base, report)
    save_json(
        base / "COMPLETE",
        {"identity": identity, "report_sha256": file_hash(base / "report.json")},
    )
    return report


def confusion(base, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = report["rows"]
    truth = sorted({r["truth"] for r in rows})
    predicted = sorted({r["predicted"] or "No prediction" for r in rows})
    matrix = np.zeros((len(truth), len(predicted)), int)
    for r in rows:
        matrix[
            truth.index(r["truth"]), predicted.index(r["predicted"] or "No prediction")
        ] += 1
    fig, ax = plt.subplots(
        figsize=(max(9, 0.7 * len(predicted)), 6), layout="constrained"
    )
    ax.imshow(matrix, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(predicted)), predicted, rotation=65, ha="right")
    ax.set_yticks(range(len(truth)), truth)
    ax.set(
        xlabel="Leading classifier candidate (before abstention)",
        ylabel="User-supplied performance label",
        title="Supervised model: one sample per performance",
    )
    for i in range(len(truth)):
        for j in range(len(predicted)):
            if matrix[i, j]:
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.savefig(base / "confusion.png", dpi=130)
    plt.close(fig)
