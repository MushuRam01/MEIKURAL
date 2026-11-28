"""Small GPU ridge controls on independent parent means, selected without calibration/external data."""

import json
import time
from collections import Counter

import numpy as np
import torch
from ragsense.common import digest, file_hash, save_json
from ragsense.encoders.mert import select_device
from ragsense.models.data import group_scores, prepare, same_training_settings
from ragsense.models.head import softmax
from ragsense.models.snapshot import capture
from ragsense.models.train import metrics
from ragsense.runtime import output


def train(cfg, experiment, dataset=None):
    base = output(cfg, experiment)
    if (base / "TRAINED").exists():
        marker = json.loads((base / "TRAINED").read_text())
        saved = json.loads((base / "model.json").read_text())
        if not same_training_settings(saved["configuration"], cfg) or marker[
            "model_sha256"
        ] != file_hash(base / "model.json"):
            raise ValueError("Ridge version/config differs")
        return
    torch.set_num_threads(cfg["cpu_threads"])
    device = select_device(cfg["device"])
    base.mkdir(parents=True, exist_ok=True)
    X, rows, meta = prepare(cfg, experiment) if dataset is None else dataset
    labels = meta["labels"]
    lookup = {c: i for i, c in enumerate(labels)}
    parents = group_scores(X, rows, "train")
    P = np.stack([r["scores"] for r in parents])
    counts = Counter(r["truth"] for r in parents)
    weights = np.array([1 / counts[r["truth"]] for r in parents])
    weights /= weights.sum()
    mean = np.sum(P * weights[:, None], axis=0).astype(np.float32)
    scale = (
        np.sqrt(np.sum((P - mean) ** 2 * weights[:, None], axis=0))
        .clip(cfg["training"]["scale_floor"])
        .astype(np.float32)
    )
    Z = np.clip(
        (X - mean) / scale,
        -cfg["training"]["feature_clip"],
        cfg["training"]["feature_clip"],
    ).astype(np.float32)
    Y = np.eye(len(labels), dtype=np.float32)[[lookup[r["truth"]] for r in parents]]
    Zp = np.clip(
        (P - mean) / scale,
        -cfg["training"]["feature_clip"],
        cfg["training"]["feature_clip"],
    ).astype(np.float32)
    weights = np.sqrt(weights * len(weights)).astype(np.float32)
    views = {
        "full": np.arange(X.shape[1]),
        "early_mean": np.arange(X.shape[1] // 4),
        "late_mean": np.arange(X.shape[1] // 2, 3 * X.shape[1] // 4),
    }
    history = []
    best = None
    best_weight = None
    started = time.perf_counter()
    for view, columns in views.items():
        if view not in cfg["training"].get("ridge_views", views):
            continue
        A = torch.tensor(Zp[:, columns] * weights[:, None], device=device)
        B = torch.tensor(Y * weights[:, None], device=device)
        kernel = A @ A.T
        identity = torch.eye(len(A), device=device)
        for penalty in cfg["training"]["ridge_penalties"]:
            coeff = torch.linalg.solve(
                kernel + float(penalty) * len(columns) * identity, B
            )
            weight = np.zeros((len(labels), X.shape[1]), np.float32)
            weight[:, columns] = (A.T @ coeff).T.cpu().numpy()
            scores = softmax(Z @ weight.T)
            selection = metrics(scores, rows, "selection", labels)
            record = {
                "view": view,
                "ridge_penalty": penalty,
                "selection_group_metrics": selection,
            }
            history.append(record)
            key = (selection["macro_f1"], selection["balanced_accuracy"], -len(history))
            if best is None or key > best:
                best = key
                best_weight = weight
                chosen = record
            print(
                experiment,
                view,
                penalty,
                "selection macro-F1",
                selection["macro_f1"],
                "accuracy",
                selection["accuracy"],
                flush=True,
            )
    centroids = np.stack(
        [np.mean(P[[r["truth"] == c for r in parents]], axis=0) for c in labels]
    )
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    np.savez_compressed(
        base / "model.npz",
        weight=best_weight,
        bias=np.zeros(len(labels), np.float32),
        mean=mean,
        scale=scale,
        centroids=centroids.astype(np.float32),
    )
    manifest = {
        "architecture": "parent_balanced_ridge_linear",
        "format_version": 1,
        "experiment": experiment,
        "source_snapshot": capture(base),
        "labels": labels,
        "names": meta["names"],
        "feature_clip": cfg["training"]["feature_clip"],
        "npz_sha256": file_hash(base / "model.npz"),
        "configuration": cfg,
        "configuration_sha256": digest(cfg),
        "feature_protocol": meta["feature_protocol"],
        "development_identity": meta["identity"],
        "selected_control": {
            k: v for k, v in chosen.items() if k != "selection_group_metrics"
        },
        "selection_metrics": chosen["selection_group_metrics"],
        "class_parent_support": dict(counts),
        "device": device,
        "seconds": time.perf_counter() - started,
        "training_rows": sum(r["role"] == "train" for r in rows),
        "training_groups": len(parents),
        "selection_groups": sum(v == "selection" for v in meta["group_roles"].values()),
        "calibration_groups": sum(
            v == "calibration" for v in meta["group_roles"].values()
        ),
        "source_sha256": file_hash(__file__),
        "limitations": [
            "Models selected only on internal selection parent groups",
            "Candidate comparison on small selection set may overfit",
            "HF artists unknown; whole-performance labels are weak window supervision",
        ],
    }
    save_json(base / "history.json", history)
    save_json(base / "model.json", manifest)
    save_json(
        base / "TRAINED",
        {
            "configuration_sha256": digest(cfg),
            "model_sha256": file_hash(base / "model.json"),
        },
    )
