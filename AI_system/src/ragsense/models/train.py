"""Recording/parent/class-balanced supervised fitting; selection never sees handpicked audio."""

import json
import time

import numpy as np
import torch
from ragsense.common import digest, file_hash, save_json
from ragsense.encoders.mert import select_device
from ragsense.evaluation.retrieval import classification_metrics
from ragsense.models.data import (
    group_scores,
    parent_weights,
    prepare,
    same_training_settings,
)
from ragsense.models.head import softmax
from ragsense.models.snapshot import capture
from ragsense.runtime import output


def metrics(scores, rows, role, labels):
    units = group_scores(scores, rows, role)
    for row in units:
        values = row.pop("scores")
        row["ranking"] = [
            {"concept_id": labels[i], "support": float(values[i])}
            for i in np.argsort(-values, kind="stable")
        ]
    return classification_metrics(units)


def train(cfg, experiment):
    base = output(cfg, experiment)
    if (base / "TRAINED").exists():
        marker = json.loads((base / "TRAINED").read_text())
        saved = json.loads((base / "model.json").read_text())
        if not same_training_settings(saved["configuration"], cfg) or marker[
            "model_sha256"
        ] != file_hash(base / "model.json"):
            raise ValueError("Completed model/config changed")
        print("Verified existing trained model", experiment, flush=True)
        return
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = select_device(cfg["device"])
    X, rows, meta = prepare(cfg, experiment)
    mask = np.array([r["role"] == "train" for r in rows])
    indices = np.where(mask)[0]
    train_rows = [rows[i] for i in indices]
    weights = parent_weights(train_rows)
    w = weights / weights.sum()
    mean = (X[mask] * w[:, None]).sum(0)
    scale = np.sqrt(((X[mask] - mean) ** 2 * w[:, None]).sum(0)).clip(
        cfg["training"]["scale_floor"]
    )
    transformed = np.clip(
        (X - mean) / scale,
        -cfg["training"]["feature_clip"],
        cfg["training"]["feature_clip"],
    ).astype(np.float32)
    labels = meta["labels"]
    lookup = {c: i for i, c in enumerate(labels)}
    y = torch.tensor([lookup[r["label_id"]] for r in train_rows], device=device)
    z = torch.tensor(transformed[mask], device=device)
    v = torch.tensor(transformed, device=device)
    weights_t = torch.tensor(weights, device=device)
    model = torch.nn.Linear(X.shape[1], len(labels)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    history = []
    best = None
    best_state = None
    started = time.perf_counter()
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        order = torch.randperm(len(y), device=device)
        total_loss = 0.0
        correct = 0
        for batch in order.split(cfg["training"]["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            logits = model(z[batch])
            loss = (
                torch.nn.functional.cross_entropy(logits, y[batch], reduction="none")
                * weights_t[batch]
            ).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch)
            correct += int((logits.argmax(1) == y[batch]).sum())
        model.eval()
        with torch.inference_mode():
            scores = softmax(model(v).cpu().numpy())
        validation = metrics(scores, rows, "selection", labels)
        key = (validation["macro_f1"], validation["balanced_accuracy"], -epoch)
        if best is None or key > best:
            best = key
            best_state = {
                k: t.detach().cpu().clone() for k, t in model.state_dict().items()
            }
            best_epoch = epoch
        history.append(
            {
                "epoch": epoch,
                "training_weighted_loss": total_loss / len(y),
                "training_window_accuracy": correct / len(y),
                "selection_group_metrics": validation,
            }
        )
        save_json(base / "history.json", history)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "configuration": cfg,
                "labels": labels,
            },
            base / "latest.pt",
        )
        print(
            f"{experiment} epoch {epoch}/{cfg['training']['epochs']}: train loss {total_loss / len(y):.4f}; selection macro-F1 {validation['macro_f1']:.4f}; accuracy {validation['accuracy']:.4f}",
            flush=True,
        )
    model.load_state_dict(best_state)
    centroids = np.stack(
        [
            np.average(
                X[mask][np.array([r["label_id"] == c for r in train_rows])],
                axis=0,
                weights=weights[np.array([r["label_id"] == c for r in train_rows])],
            )
            for c in labels
        ]
    )
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    np.savez_compressed(
        base / "model.npz",
        weight=best_state["weight"].numpy(),
        bias=best_state["bias"].numpy(),
        mean=mean,
        scale=scale,
        centroids=centroids.astype(np.float32),
    )
    support = {
        c: len({r["evidence_group"] for r in train_rows if r["label_id"] == c})
        for c in labels
    }
    manifest = {
        "architecture": "standardized_linear",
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
        "selected_epoch": best_epoch,
        "selection_metrics": history[best_epoch - 1]["selection_group_metrics"],
        "class_parent_support": support,
        "device": device,
        "seconds": time.perf_counter() - started,
        "training_rows": len(train_rows),
        "training_groups": len({r["evidence_group"] for r in train_rows}),
        "selection_groups": sum(v == "selection" for v in meta["group_roles"].values()),
        "calibration_groups": sum(
            v == "calibration" for v in meta["group_roles"].values()
        ),
        "sources": {"models/train.py": file_hash(__file__)},
        "limitations": [
            "Weak recording labels; windows not independently verified",
            "Combined HF principal artists unknown",
            "Small selection/calibration support; external set previously explored",
        ],
    }
    save_json(base / "model.json", manifest)
    save_json(
        base / "TRAINED",
        {
            "configuration_sha256": digest(cfg),
            "model_sha256": file_hash(base / "model.json"),
        },
    )
    print(json.dumps(manifest, indent=2), flush=True)
