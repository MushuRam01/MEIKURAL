"""Parent-balanced CUDA fitting, group selection and untouched calibration."""

import importlib.metadata
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from meikural_v2.common import (
    ROOT,
    feature_protocol,
    file_hash,
    output,
    save_json,
    write_rows,
)
from meikural_v2.data import matrix
from meikural_v2.model import Model, Network, softmax
from meikural_v2.scoring import group_scores, wilson_lower
from ragsense.encoders.mert import select_device
from ragsense.models.data import parent_weights
from scipy.optimize import minimize_scalar
from torch import nn


def metrics(scores, rows, role, labels):
    groups = group_scores(scores, rows, role)
    if not groups:
        return {"accuracy": None, "macro_recall": None, "groups": 0}
    hits = []
    by = defaultdict(list)
    for g in groups:
        correct = labels[int(np.argmax(g["scores"]))] == g["truth"]
        hits.append(correct)
        by[g["truth"]].append(correct)
    return {
        "accuracy": float(np.mean(hits)),
        "macro_recall": float(np.mean([np.mean(v) for v in by.values()])),
        "groups": len(groups),
    }


def inputs(kind, X, M):
    return np.concatenate([X, M], axis=1) if kind == "fusion_mlp" else X


def fit_control(cfg, kind, X, rows, labels, names, folder):
    c = cfg["training"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = select_device(cfg["device"])
    torch.set_num_threads(8)
    train = np.array([r["role"] == "train" for r in rows])
    selection = np.array([r["role"] == "selection" for r in rows])
    weights = parent_weights([r for r in rows if r["role"] == "train"])
    mean = np.average(X[train], axis=0, weights=weights).astype(np.float32)
    scale = (
        np.sqrt(np.average((X[train] - mean) ** 2, axis=0, weights=weights))
        .clip(0.0001)
        .astype(np.float32)
    )
    z = np.clip((X - mean) / scale, -8, 8).astype(np.float32)
    y = np.array(
        [labels.index(r["label_id"]) if r["label_id"] in labels else -1 for r in rows]
    )
    best = None
    history = []
    bestkey = (-1, -1)
    if kind == "pitch_ridge":
        tz = torch.from_numpy(z[train]).to(device)
        w = torch.from_numpy(weights).to(device)
        design = torch.cat([tz, torch.ones((len(tz), 1), device=device)], 1)
        target = torch.nn.functional.one_hot(
            torch.from_numpy(y[train]).to(device), len(labels)
        ).float()
        A = design.T @ (design * w[:, None])
        B = design.T @ (target * w[:, None])
        penalty = torch.eye(A.shape[0], device=device) * len(tz) * 0.1
        penalty[-1, -1] = 0
        fitted = torch.linalg.solve(A + penalty, B).cpu().numpy()
        best = {"weight": fitted[:-1], "bias": fitted[-1]}
        logits = z @ best["weight"] + best["bias"]
        history = [{"epoch": 1, **metrics(softmax(logits), rows, "selection", labels)}]
    else:
        model = Network(z.shape[1], len(labels), c["hidden"], c["dropout"]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
        )
        tz = torch.from_numpy(z[train]).to(device)
        ty = torch.from_numpy(y[train]).to(device)
        tw = torch.from_numpy(weights).to(device)
        evaluate = torch.from_numpy(z[selection]).to(device)
        for epoch in range(1, c["epochs"] + 1):
            model.train()
            order = torch.randperm(len(tz), device=device)
            total = 0
            for indices in order.split(c["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                loss = (
                    nn.functional.cross_entropy(
                        model(tz[indices]),
                        ty[indices],
                        label_smoothing=c["label_smoothing"],
                        reduction="none",
                    )
                    * tw[indices]
                ).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            model.eval()
            with torch.inference_mode():
                pred = softmax(model(evaluate).cpu().numpy())
            selected = [r for r in rows if r["role"] == "selection"]
            result = metrics(pred, selected, "selection", labels)
            result.update(epoch=epoch, training_loss=total / len(tz))
            history.append(result)
            key = (result["macro_recall"], result["accuracy"])
            if key > bestkey:
                bestkey = key
                best = {
                    k: v.detach().cpu().numpy().copy()
                    for k, v in model.state_dict().items()
                }
            if epoch % 10 == 0:
                print(kind, epoch, result, flush=True)
        model.load_state_dict(
            {k: torch.from_numpy(v).to(device) for k, v in best.items()}
        )
        model.eval()
        with torch.inference_mode():
            logits = np.concatenate(
                [
                    model(torch.from_numpy(part).to(device)).cpu().numpy()
                    for part in np.array_split(z, max(1, len(z) // 256))
                ]
            )
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "weights.npz", mean=mean, scale=scale, **best)
    meta = {
        "kind": kind,
        "hidden": c["hidden"],
        "labels": labels,
        "names": names,
        "configuration": cfg,
        "feature_protocol": feature_protocol(cfg),
        "weights_sha256": file_hash(folder / "weights.npz"),
        "selection": metrics(softmax(logits), rows, "selection", labels),
        "device": device,
        "parameters": sum(v.size for v in best.values()),
        "source_hashes": {
            str(p.relative_to(ROOT)): file_hash(p)
            for p in (ROOT / "AI_system_v2/src/meikural_v2").glob("*.py")
        },
    }
    for relative, expected in meta["source_hashes"].items():
        destination = folder / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
        if file_hash(destination) != expected:
            raise ValueError("Source changed while capturing fitted model")
    meta["package_versions"] = {
        name: importlib.metadata.version(name)
        for name in ["torch", "numpy", "scipy", "essentia", "Flask"]
    }
    save_json(folder / "model.json", meta)
    save_json(folder / "history.json", history)
    return logits, meta


def calibrate(cfg, model, logits, rows):
    labels = model["labels"]
    selection = group_scores(softmax(logits), rows, "selection")
    # Temperature uses selection only; calibration stays outside model/temperature selection.
    mask = np.array([r["role"] == "selection" for r in rows])

    def objective(log_t):
        scores = softmax(logits[mask] / np.exp(log_t))
        grouped = group_scores(
            scores, [r for r in rows if r["role"] == "selection"], "selection"
        )
        return -float(
            np.mean(
                [
                    np.log(max(g["scores"][labels.index(g["truth"])], 1e-12))
                    for g in grouped
                ]
            )
        )

    fit = minimize_scalar(objective, bounds=(-2, 4), method="bounded")
    temperature = float(np.exp(fit.x))
    groups = group_scores(softmax(logits / temperature), rows, "calibration")
    residuals = np.asarray([1 - g["scores"][labels.index(g["truth"])] for g in groups])
    n = len(residuals)
    alpha = cfg["reliability"]["alpha"]
    rank = max(1, int(np.ceil((n + 1) * (1 - alpha))))
    q = float(np.sort(residuals)[rank - 1]) if n and rank <= n else 1.0
    support = Counter(g["truth"] for g in groups)
    train_groups = defaultdict(set)
    for r in rows:
        if r["role"] == "train":
            train_groups[r["label_id"]].add(r["evidence_group"])
    ood_groups = group_scores(softmax(logits / temperature), rows, "ood_calibration")
    ood = sorted(float(np.max(g["scores"])) for g in ood_groups)
    allowed = int(
        np.floor(len(ood) * cfg["reliability"]["maximum_ood_fit_false_known"])
    )
    threshold = float(np.nextafter(ood[-allowed - 1], np.inf)) if ood else None
    predicted = Counter()
    correct = Counter()
    for g in groups:
        label = labels[int(np.argmax(g["scores"]))]
        predicted[label] += 1
        correct[label] += int(label == g["truth"])
    return {
        "ood_score_floor": threshold,
        "ood_fit_groups": len(ood),
        "ood_fit_false_known": sum(v >= threshold for v in ood) / len(ood)
        if ood
        else None,
        "predicted_class_groups": dict(predicted),
        "class_precision_lower_bound": {
            k: wilson_lower(correct[k], v) for k, v in predicted.items()
        },
        "aggregation": "overlap_normalised_real_duration_v1",
        "temperature": temperature,
        "conformal_quantile": q,
        "alpha": alpha,
        "groups": n,
        "class_calibration_support": dict(support),
        "class_training_support": {k: len(v) for k, v in train_groups.items()},
        "status": "limited_empirical_calibration",
        "scope": "Combined recording-group development; unknown artists and domain shift invalidate universal guarantees",
        "temperature_selection_groups": len(selection),
    }


def train(cfg, extra=None, target=None, chosen=None):
    base = Path(target) if target else output(cfg) / "models"
    if (base / "COMPLETE").exists():
        print("Completed immutable model run exists:", base)
        return
    X, M, rows, old, failed = matrix(cfg)
    if extra:
        X = np.concatenate([X, extra["X"]])
        M = np.concatenate([M, extra["M"]])
        rows += extra["rows"]
    labels = list(old["labels"])
    names = dict(old["names"])
    if extra:
        names.update(extra.get("names", {}))
        labels.extend(sorted(set(names) - set(labels)))
    candidates = []
    for kind in [chosen] if chosen else cfg["training"]["controls"]:
        folder = base / kind
        if (folder / "model.json").exists():
            model = Model(folder)
            logits = model.logits(inputs(kind, X, M))
            meta = model.meta
        else:
            logits, meta = fit_control(
                cfg, kind, inputs(kind, X, M), rows, labels, names, folder
            )
        candidates.append(
            (
                meta["selection"]["macro_recall"],
                meta["selection"]["accuracy"],
                kind,
                logits,
                meta,
            )
        )
    # Stable tie break follows the predeclared controls list.
    selected = max(candidates, key=lambda r: r[:2])
    kind, logits, meta = selected[2:]
    calibration = calibrate(cfg, meta, logits, rows)
    meta.update(temperature=calibration["temperature"])
    save_json(base / kind / "model.json", meta)
    report = {
        "kind": kind,
        "model_path": str((base / kind).relative_to(ROOT))
        if (base / kind).is_relative_to(ROOT)
        else str(base / kind),
        "controls": [
            {k: m[k] for k in ["kind", "selection", "parameters", "device"]}
            for *_, m in candidates
        ],
        "calibration": calibration,
        "failed_windows": failed,
        "feature_protocol": feature_protocol(cfg),
        "selection_frozen_before_external": True,
        "training_rows": sum(r["role"] == "train" for r in rows),
        "metrics": {
            role: metrics(
                softmax(logits / calibration["temperature"]), rows, role, labels
            )
            for role in ["train", "selection", "calibration"]
        },
    }
    save_json(base / "release.json", report)
    np.savez_compressed(
        base / "reference.npz",
        X=X[[r["role"] == "train" for r in rows]],
        M=M[[r["role"] == "train" for r in rows]],
    )
    write_rows(base / "reference.jsonl", [r for r in rows if r["role"] == "train"])
    save_json(
        base / "COMPLETE",
        {
            "release_sha256": file_hash(base / "release.json"),
            "model_sha256": file_hash(base / kind / "model.json"),
            "reference_sha256": file_hash(base / "reference.npz"),
            "rows_sha256": file_hash(base / "reference.jsonl"),
        },
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "failed_windows"}, indent=2
        ),
        flush=True,
    )
    return report
