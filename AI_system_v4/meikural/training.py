"""Grouped performance-supervised CNN sweep; no protected episodes enter fitting."""

import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from meikural.common import (
    artifacts,
    config,
    digest,
    file_hash,
    models_root,
    numerical_sources,
    save_json,
)
from meikural.encoder import Encoder, pool
from meikural.preprocessing import load_payload, validate_receipt


def torch_save(path, value):
    tmp = Path(path).with_suffix(".tmp.pt")
    torch.save(value, tmp)
    os.replace(tmp, path)


def records(state, roles, allow_missing=False):
    result = []
    for row in state["rows"]:
        if row["role"] not in roles:
            continue
        if file_hash(row["source_path"]) != row["audio_sha256"]:
            raise ValueError("Source changed: " + row["performance_id"])
        folder = state["folder"] / "recordings" / row["performance_id"]
        expected = digest(
            [
                state["protocol"],
                row["audio_sha256"],
                state["chunks"][row["performance_id"]],
            ]
        )
        if allow_missing and not (folder / "COMPLETE.json").exists():
            continue
        receipt = validate_receipt(folder, expected)
        ready = {e["chunk_id"]: e for e in receipt["chunks"] if e["status"] == "ready"}
        chunks = [
            dict(
                c,
                feature_path=folder / ready[c["chunk_id"]]["path"],
                feature_sha256=ready[c["chunk_id"]]["sha256"],
            )
            for c in state["chunks"][row["performance_id"]]
            if c["chunk_id"] in ready
        ]
        result.append(
            dict(
                row,
                prepared_chunks=chunks,
                receipt_sha256=file_hash(folder / "receipt.json"),
            )
        )
    return result


def groups(rows):
    grouped = {}
    for row in rows:
        if not row["prepared_chunks"]:
            continue
        key = row["parent_group_id"]
        if key not in grouped:
            grouped[key] = {
                "group": key,
                "label": row["label_id"],
                "rows": [],
                "chunks": [],
            }
        if grouped[key]["label"] != row["label_id"]:
            raise ValueError("Conflicting performance labels in parent group: " + key)
        grouped[key]["rows"].append(row)
        grouped[key]["chunks"].extend(row["prepared_chunks"])
    return list(grouped.values())


def selected_chunks(chunks, maximum, rng):
    if maximum is None or len(chunks) <= maximum:
        return chunks
    # Distributed sampling over stable asset/chunk order, with no invented HF chronology.
    return [
        chunks[int(rng.choice(indices))]
        for indices in np.array_split(np.arange(len(chunks)), maximum)
    ]


class FeatureStore:
    """Bounded RAM cache; verify each payload before reuse, retain compact float16 arrays."""

    def __init__(self, maximum_gib=8):
        self.maximum_bytes = int(maximum_gib * 1024**3)
        self.bytes = 0
        self.data = {}

    def get(self, chunk):
        key = (str(chunk["feature_path"]), chunk["feature_sha256"])
        if key in self.data:
            return self.data[key]
        data = load_payload(chunk["feature_path"], chunk["feature_sha256"])
        data = {key: data[key] for key in ("stft", "valid_frames")}
        if (
            data["stft"].shape != (240, 1292)
            or not np.isfinite(data["stft"]).all()
            or data["valid_frames"].shape != (1292,)
            or data["valid_frames"].dtype != np.bool_
            or not data["valid_frames"].any()
        ):
            raise ValueError("Invalid CNN payload")
        size = sum(a.nbytes for a in data.values())
        if self.bytes + size <= self.maximum_bytes:
            for a in data.values():
                a.flags.writeable = False
            self.data[key] = data
            self.bytes += size
        return data


def encode_chunks(
    model, chunks, device, verify=True, store=None, mixed_precision=False
):
    if not chunks:
        raise ValueError("No valid CNN chunks")
    settings = config()["encoder"]
    microbatch = settings["microbatch_chunks"]
    if microbatch < 1:
        raise ValueError("Chunk batch must be positive")
    vectors = []
    for offset in range(0, len(chunks), microbatch):
        data = []
        for chunk in chunks[offset : offset + microbatch]:
            if store is not None:
                payload = store.get(chunk)
            else:
                payload = (
                    load_payload(chunk["feature_path"], chunk["feature_sha256"])
                    if verify
                    else _npz(chunk["feature_path"])
                )
                if (
                    payload["stft"].shape != (240, 1292)
                    or not np.isfinite(payload["stft"]).all()
                ):
                    raise ValueError("Invalid CNN payload")
            data.append(payload)
        x = torch.from_numpy(np.stack([d["stft"] for d in data]).astype(np.float32))[
            :, None
        ].to(device)
        mask = torch.from_numpy(np.stack([d["valid_frames"] for d in data])).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed_precision):
            vector, _ = model(x, mask)
        # Pooling and performance-level classification remain FP32.
        vectors.append(vector.float())
    return torch.cat(vectors)


def _npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {"stft": data["stft"], "valid_frames": data["valid_frames"]}


def metrics(truth, scores, labels):
    if not len(truth):
        return {"groups": 0, "top1": None, "top3": None, "macro_recall": None}
    truth = np.asarray(truth)
    scores = np.asarray(scores)
    ranking = np.argsort(-scores, axis=1)
    guess = ranking[:, 0]
    confusion = np.zeros((len(labels), len(labels)), int)
    np.add.at(confusion, (truth, guess), 1)
    return {
        "groups": len(truth),
        "top1": float(np.mean(guess == truth)),
        "top3": float(
            np.mean((ranking[:, : min(3, len(labels))] == truth[:, None]).any(1))
        ),
        "macro_recall": float(
            np.mean([np.mean(guess[truth == c] == c) for c in np.unique(truth)])
        ),
        "labels": labels,
        "confusion": confusion.tolist(),
    }


def evaluate(model, grouped, labels, device, store=None):
    model.eval()
    truth = []
    scores = []
    predictions = []
    with torch.inference_mode():
        for group in grouped:
            if group["label"] not in labels:
                continue
            chunk = group["chunks"]
            z = encode_chunks(model, chunk, device, verify=False, store=store)
            vector = pool(z, [c["overlap_weight_seconds"] for c in chunk])
            logits = model.classifier(vector).cpu().numpy()
            truth.append(labels.index(group["label"]))
            scores.append(logits)
            predictions.append(
                {
                    "group": group["group"],
                    "truth": group["label"],
                    "scores": logits.tolist(),
                }
            )
    return dict(metrics(truth, scores, labels), predictions=predictions)


def embedding_health(vectors):
    a = np.asarray(vectors, float)
    if a.ndim != 2 or len(a) < 2:
        return {"status": "insufficient_evidence", "rows": len(a)}
    singular = np.linalg.svd(a - a.mean(0), compute_uv=False)
    energy = singular**2
    prob = energy / max(energy.sum(), 1e-12)
    norms = np.linalg.norm(a, axis=1)
    return {
        "rows": len(a),
        "dimension": a.shape[1],
        "mean_norm": float(norms.mean()),
        "mean_coordinate_variance": float(a.var(0).mean()),
        "effective_rank": float(
            np.exp(-np.sum(prob[prob > 0] * np.log(prob[prob > 0])))
        ),
        "mean_distinct_cosine": float(
            (np.square(a.sum(0)).sum() - np.square(a).sum()) / (len(a) * (len(a) - 1))
        ),
    }


def train_dimension(state, dimension, epochs=None, smoke=False, store=None):
    cfg = config()
    fit = records(state, {"fit"}, allow_missing=smoke)
    selection = records(state, {"selection"}, allow_missing=smoke)
    labels = sorted(
        {
            r["label_id"]
            for r in state["rows"]
            if r["role"] == "fit" and r["eligible_for_fitting"]
        }
    )
    fitting = groups(fit)
    validation = groups(selection)
    if not smoke and {g["label"] for g in fitting} != set(labels):
        raise ValueError(
            "Fitting concepts lack CNN inputs; see music status; no classes will be silently dropped"
        )
    if {g["group"] for g in fitting} & {g["group"] for g in validation}:
        raise ValueError("Fitting/selection parent intersection")
    if smoke:
        common = sorted(
            {g["label"] for g in fitting} & {g["label"] for g in validation}
        )[:2]
        if len(common) < 2:
            raise ValueError("Smoke needs two fitting/selection concepts")
        labels = common
        fitting = [next(g for g in fitting if g["label"] == label) for label in common]
        validation = [
            next(g for g in validation if g["label"] == label) for label in common
        ]
    folder = (
        artifacts() / "smoke_models" / config()["version"] if smoke else models_root()
    ) / f"D{dimension}"
    folder.mkdir(parents=True, exist_ok=True)
    settings = cfg["encoder"]
    identity = {
        "version": cfg["version"],
        "torch_version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "dimension": dimension,
        "labels": labels,
        "protocol": state["protocol"],
        "dataset": state["header"]["identity"],
        "encoder_settings": settings,
        "seed": cfg["seed"],
        "sources": numerical_sources(),
        "roster": {r["performance_id"]: r["receipt_sha256"] for r in fit + selection},
        "scope": "smoke" if smoke else "full_development",
    }
    if (folder / "run.json").exists() and json.loads(
        (folder / "run.json").read_text()
    ) != identity:
        raise ValueError("Existing model run differs; version the release")
    save_json(folder / "run.json", identity)
    if (folder / "COMPLETE.json").exists():
        load_release(folder, state, device="cpu")
        return json.loads((folder / "metrics.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mixed_precision = device == "cuda" and settings.get("precision") == "bf16"
    if mixed_precision and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe requires CUDA BF16 support")
    if store is None:
        store = FeatureStore(settings.get("feature_cache_gib", 0))
    torch.manual_seed(cfg["seed"])
    model = Encoder(dimension, len(labels), settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    start = 0
    best = (-1.0, -1.0)
    stall = 0
    history = []
    if (folder / "last.pt").exists():
        saved = torch.load(folder / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"] + 1
        best = tuple(saved["best"])
        stall = saved["stall"]
        history = saved["history"]
    began = time.monotonic()
    for epoch in range(
        start,
        start if stall >= settings["patience"] else (epochs or settings["epochs"]),
    ):
        torch.manual_seed(cfg["seed"] + epoch)
        rng = np.random.default_rng(cfg["seed"] + epoch)
        order = rng.permutation(len(fitting))
        model.train()
        losses = []
        for offset in range(0, len(order), settings["batch_size"]):
            batch = order[offset : offset + settings["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                group = fitting[i]
                chosen = selected_chunks(
                    group["chunks"], settings["maximum_chunks"], rng
                )
                vector = pool(
                    encode_chunks(
                        model,
                        chosen,
                        device,
                        verify=False,
                        store=store,
                        mixed_precision=mixed_precision,
                    ),
                    [c["overlap_weight_seconds"] for c in chosen],
                )
                loss = F.cross_entropy(
                    model.classifier(vector)[None],
                    torch.tensor([labels.index(group["label"])], device=device),
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                (loss / len(batch)).backward()
                losses.append(float(loss.detach()))
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all()
                for p in model.parameters()
            ):
                raise ValueError("Nonfinite CNN gradients")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            update = offset // settings["batch_size"] + 1
            if update == 1 or update % 4 == 0 or offset + len(batch) == len(order):
                print(
                    f"D{dimension} epoch {epoch + 1}: update {update}/{(len(order) + settings['batch_size'] - 1) // settings['batch_size']}; loss={float(np.mean(losses)):.5f}",
                    flush=True,
                )
        report = evaluate(model, validation, labels, device, store=store)
        if report["macro_recall"] is None:
            raise ValueError("No grouped known selection support")
        score = (report["macro_recall"], report["top1"])
        improved = score > best
        if improved:
            best = score
            stall = 0
            torch_save(folder / "best.pt", {"model": model.state_dict()})
            save_json(folder / "best_selection.json", report)
        else:
            stall += 1
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "selection": {
                    k: report[k] for k in ("groups", "top1", "top3", "macro_recall")
                },
                "elapsed_seconds": time.monotonic() - began,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        torch_save(
            folder / "last.pt",
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best": best,
                "stall": stall,
                "history": history,
            },
        )
        save_json(folder / "history.json", history)
        if stall >= settings["patience"]:
            break
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"]
    )
    report = {
        "dimension": dimension,
        "parameters": sum(p.numel() for p in model.parameters()),
        "selection": evaluate(model, validation, labels, device, store=store),
        "scope": identity["scope"],
        "training_performances": len(fitting),
        "selection_performances": len(validation),
        "epochs_completed": len(history),
        "seconds_this_invocation": time.monotonic() - began,
        "runtime_device": device,
        "effective_batch": {
            "performances": settings["batch_size"],
            "maximum_chunks_per_performance": settings["maximum_chunks"],
            "microbatch_chunks": settings["microbatch_chunks"],
            "precision": "bf16_forward_fp32_pool_loss" if mixed_precision else "fp32",
        },
        "feature_cache_bytes": store.bytes,
        "accuracy_scope": "grouped development selection, not blind testing",
    }
    save_json(folder / "metrics.json", report)
    save_json(
        folder / "COMPLETE.json",
        {
            "checkpoint_sha256": file_hash(folder / "best.pt"),
            "run_sha256": file_hash(folder / "run.json"),
            "metrics_sha256": file_hash(folder / "metrics.json"),
        },
    )
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def load_release(folder, state, device="cpu"):
    folder = Path(folder)
    marker = json.loads((folder / "COMPLETE.json").read_text())
    run = json.loads((folder / "run.json").read_text())
    if (
        run.get("torch_version") != str(torch.__version__)
        or run.get("cuda_build") != torch.version.cuda
    ):
        raise ValueError("Model Torch/CUDA runtime differs from the fitted release")
    for name, key in [
        ("best.pt", "checkpoint_sha256"),
        ("run.json", "run_sha256"),
        ("metrics.json", "metrics_sha256"),
    ]:
        if file_hash(folder / name) != marker[key]:
            raise ValueError("Model release checksum mismatch")
    if (
        run["protocol"] != state["protocol"]
        or run["dataset"] != state["header"]["identity"]
        or run["sources"] != numerical_sources()
    ):
        raise ValueError("Model/preprocessing/source identity mismatch")
    model = Encoder(
        run["dimension"], len(run["labels"]), run["encoder_settings"]["dropout"]
    ).to(device)
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"]
    )
    model.eval()
    return model, run, marker
