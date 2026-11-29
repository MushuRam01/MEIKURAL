"""Recording-group MIL fitting, resumable seeds and calibration outside model selection."""

import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.nn import functional as F

from meikural_v3.common import (
    ROOT,
    digest,
    file_hash,
    output,
    packages,
    save_json,
    sources,
    writer,
)
from meikural_v3.data import Registry, prepared
from meikural_v3.features import Features
from meikural_v3.model import Hierarchy


def softmax(x):
    x = np.asarray(x, float)
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def metrics(rows, labels):
    known = [r for r in rows if r["truth"] in labels]
    by = defaultdict(list)
    for row in known:
        by[row["truth"]].append(
            int(labels[int(np.argmax(row["logits"]))] == row["truth"])
        )
    return {
        "known_groups": len(known),
        "unknown_groups": len(rows) - len(known),
        "accuracy": float(np.mean([x for values in by.values() for x in values]))
        if known
        else None,
        "macro_recall": float(np.mean([np.mean(v) for v in by.values()]))
        if known
        else None,
        "scope": "known trained identities only; parent-level exploratory combined development",
    }


def atomic_torch(path, value):
    path = Path(path)
    temp = path.with_suffix(".writing")
    torch.save(value, temp)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)


def role_groups(registry, role, selected=None):
    groups = defaultdict(list)
    for row in registry.rows if selected is None else selected:
        if row["role"] == role:
            groups[row["evidence_group"]].append(row)
    for rows in groups.values():
        if len({r["label_id"] for r in rows}) != 1:
            raise ValueError("Conflicting parent labels")
    return dict(groups)


def prediction(model, extractor, rows, device, limit=None):
    outputs = []
    for row in rows:
        receipt = extractor.receipt_path(row["file_checksum"])
        windows, _ = extractor.load(receipt, device, limit)
        outputs.append(model(windows))
    return {
        "logits": torch.stack([r["logits"] for r in outputs]).mean(0),
        "embedding": F.normalize(
            torch.stack([r["embedding"] for r in outputs]).mean(0), dim=0
        ),
        "assets": list(zip(rows, outputs)),
    }


def score(model, extractor, groups, device):
    model.eval()
    rows = []
    with torch.inference_mode():
        for group, assets in groups.items():
            pred = prediction(model, extractor, assets, device)
            rows.append(
                {
                    "group": group,
                    "truth": assets[0]["label_id"],
                    "logits": pred["logits"].float().cpu().tolist(),
                    "embedding": pred["embedding"].float().cpu().tolist(),
                }
            )
    return rows


def supervised_contrastive(embeddings, labels, temperature=0.1, parents=None):
    if len(embeddings) < 2:
        return embeddings.sum() * 0
    similarity = (
        F.normalize(embeddings, dim=-1)
        @ F.normalize(embeddings, dim=-1).T
        / temperature
    )
    eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    allowed = ~eye
    if parents is not None:
        allowed = allowed & torch.tensor(
            [[a != b for b in parents] for a in parents], device=labels.device
        )
    positives = (labels[:, None] == labels[None]) & allowed
    keep = positives.any(1) & ((labels[:, None] != labels[None]) & allowed).any(1)
    if not keep.any():
        return embeddings.sum() * 0
    logp = similarity - torch.logsumexp(
        similarity.masked_fill(~allowed, -torch.inf), dim=1, keepdim=True
    )
    return -(logp.masked_fill(~positives, 0).sum(1) / positives.sum(1).clamp_min(1))[
        keep
    ].mean()


def masked_view(windows):
    result = []
    for item in windows:
        view = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in item.items()
        }
        indices = torch.nonzero(view["valid"][0], as_tuple=False).flatten()
        count = max(1, len(indices) // 10)
        if len(indices) > count:
            start = int(torch.randint(len(indices) - count + 1, ()).item())
            view["valid"][0, indices[start : start + count]] = False
        result.append(view)
    return result


def class_weights(labels, frequencies, device, normalise=False):
    values = torch.tensor([1 / frequencies[label] for label in labels], device=device)
    # Keep equal total class mass without shrinking the expected classification loss.
    if normalise:
        values = values * sum(frequencies.values()) / len(labels)
    return values


def _device(cfg):
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA profile unavailable; create a separately versioned CPU profile"
        )
    return cfg["device"]


def fit(cfg, **kwargs):
    base = Path(kwargs.get("target") or output(cfg) / "models").resolve()
    if not base.is_relative_to(output(cfg)):
        raise ValueError("Training output must remain under the V3 artifact root")
    base.mkdir(parents=True, exist_ok=True)
    with writer(base / ".fit.lock"):
        return _fit(cfg, **kwargs)


def _fit(
    cfg,
    selected=None,
    target=None,
    epochs=None,
    seeds=None,
    resume=False,
    extra=None,
    teacher=None,
):
    registry = Registry(cfg)
    if not cfg["smoke"]:
        prepared(cfg)
    elif selected is None:
        raise ValueError("Smoke fitting needs an explicit bounded roster")
    if selected is not None:
        for row in selected:
            original = registry.by_id.get(row["inventory_id"])
            if original is None or original["file_checksum"] != row["file_checksum"]:
                raise ValueError("Episode source is not in the admitted registry")
            if row["role"] != original["role"] and not (
                cfg.get("fit_only_episode") is True
                and original["role"] == "fit"
                and row["role"] == "selection"
            ):
                raise ValueError("Episode illegally reclassified a protected role")
    extractor = Features(cfg, registry)
    from meikural_v3.annotations import load_annotations, task_loss, task_support

    annotations = load_annotations(cfg, registry)
    device = _device(cfg)
    torch.set_num_threads(4)
    fit_groups = role_groups(registry, "fit", selected)
    for row in extra or []:
        if (
            row["role"] != "fit"
            or not row.get("feedback_id")
            or row["evidence_group"] in fit_groups
        ):
            raise ValueError("Invalid or duplicate learning episode")
        if file_hash(row["source_path"]) != row["file_checksum"]:
            raise ValueError("Previously reviewed learning source changed")
        fit_groups[row["evidence_group"]] = [row]
    selection = role_groups(registry, "selection", selected)
    if not fit_groups or (not selection and not cfg.get("fixed_epoch_refit")):
        raise ValueError("Disjoint fitting and selection parent groups required")
    labels = sorted({v[0]["label_id"] for v in fit_groups.values()})
    base = Path(target) if target else output(cfg) / "models"
    base.mkdir(parents=True, exist_ok=True)
    identity = digest(
        {
            "config": cfg,
            "registry": registry.identity,
            "features": extractor.protocol,
            "source": sources(),
            "fit_rows": fit_groups,
            "selection_rows": selection,
            "labels": labels,
            "epochs": epochs or cfg["training"]["max_epochs"],
            "seeds": seeds or cfg["perception"]["ensemble_seeds"],
            "teacher": teacher,
        }
    )
    if (base / "COMPLETE").exists():
        marker = json.loads((base / "COMPLETE").read_text())
        if marker["identity"] != identity:
            raise ValueError("Completed run identity differs; use a new version")
        return json.loads((base / "release.json").read_text())
    old = base / "run.json"
    if old.exists() and json.loads(old.read_text())["identity"] != identity:
        raise ValueError("Partial run identity drift; use a new version")
    save_json(
        old,
        {
            "identity": identity,
            "cfg": cfg,
            "packages": packages(),
            "source_hashes": sources(),
            "labels": labels,
            "registry": registry.identity,
            "feature_protocol": extractor.protocol,
            "teacher": teacher,
        },
    )
    save_json(base / "roster.json", {"fit": fit_groups, "selection": selection})
    for relative, expected in sources().items():
        destination = base / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
        if file_hash(destination) != expected:
            raise ValueError("Source changed during snapshot")
    records = []
    teacher_models, teacher_labels = [], []
    if teacher:
        teacher_models, teacher_release = load(
            teacher["config"], teacher["path"], device
        )
        teacher_labels = teacher_release["labels"]
    for seed in seeds or cfg["perception"]["ensemble_seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = Hierarchy(cfg["perception"], len(labels)).to(device)
        if cfg.get("warm_start_release") and not extra:
            warm = cfg["warm_start_release"]
            warm_path = Path(warm["path"])
            if file_hash(warm_path / "release.json") != warm["release_sha256"]:
                raise ValueError("Warm-start release changed")
            manifest = json.loads((warm_path / "release.json").read_text())
            previous, _ = load(manifest["config"], warm_path)
            if manifest["labels"] != labels or set(manifest["fit_groups"]) != set(
                fit_groups
            ):
                raise ValueError("Warm-start fitting roster/class map differs")
            member = manifest["models"][
                [r["seed"] for r in manifest["models"]].index(seed)
            ]
            status = model.load_state_dict(
                torch.load(member["weights"], weights_only=True, map_location=device),
                strict=False,
            )
            if status.unexpected_keys or any(
                not key.startswith("frontend.") for key in status.missing_keys
            ):
                raise ValueError(
                    "Warm-start architecture differs beyond the new adapters"
                )
            del previous
        adapter_ids = (
            {id(p) for p in model.frontend.parameters()}
            if model.frontend is not None
            else set()
        )
        parameter_groups = [
            {
                "params": [p for p in model.parameters() if id(p) not in adapter_ids],
                "lr": cfg["training"]["head_learning_rate"],
                "base_lr": cfg["training"]["head_learning_rate"],
            }
        ]
        if adapter_ids:
            parameter_groups.append(
                {
                    "params": list(model.frontend.parameters()),
                    "lr": cfg["training"]["adapter_learning_rate"],
                    "base_lr": cfg["training"]["adapter_learning_rate"],
                }
            )
        optimizer = torch.optim.AdamW(
            parameter_groups, weight_decay=cfg["training"]["weight_decay"]
        )
        folder = base / f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "last.pt"
        first, best, history, stale = 0, (-1.0, -1.0, -math.inf), [], 0
        if checkpoint.exists():
            if not resume:
                raise ValueError("Partial training exists; use --resume")
            saved = torch.load(checkpoint, weights_only=True, map_location=device)
            if saved["identity"] != identity:
                raise ValueError("Checkpoint identity mismatch")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            first, best, history, stale = (
                saved["epoch"],
                tuple(saved["best"]),
                saved["history"],
                saved["stale"],
            )
            torch.set_rng_state(saved["rng"].cpu())
            if device == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
        count = epochs or cfg["training"]["max_epochs"]
        keys = sorted(fit_groups)
        frequencies = Counter(fit_groups[k][0]["label_id"] for k in keys)
        old_mass = sum(
            1 / frequencies[fit_groups[k][0]["label_id"]]
            for k in keys
            if not fit_groups[k][0].get("feedback_id")
        )
        new_mass = sum(
            1 / frequencies[fit_groups[k][0]["label_id"]]
            for k in keys
            if fit_groups[k][0].get("feedback_id")
        )
        epoch_range = (
            range(first, count)
            if stale < cfg["training"]["early_stop_patience"]
            else ()
        )
        for epoch in epoch_range:
            model.train()
            width = cfg["train_groups_per_step"]
            effective = cfg["training"]["effective_batch_recording_groups"]
            if effective < width or effective % width:
                raise ValueError("Effective batch must be a multiple of the microbatch")
            contrastive_enabled = (
                cfg["training"]["loss_weights"]["supervised_contrastive"] > 0
            )
            if contrastive_enabled:
                from meikural_v3.sampling import parent_batches

                batches, occurrences = parent_batches(fit_groups, width, seed + epoch)
                schedule = [key for batch in batches for key in batch]
                if not any(
                    len({fit_groups[k][0]["label_id"] for k in batch}) > 1
                    and len({fit_groups[k][0]["label_id"] for k in batch}) < len(batch)
                    for batch in batches
                ):
                    raise ValueError(
                        "Contrastive recipe has no independent positive-and-negative batch"
                    )
            else:
                schedule = list(np.random.default_rng(seed + epoch).permutation(keys))
                occurrences = Counter(schedule)
            order = [keys.index(key) for key in schedule]
            losses, contrastive_losses, classification_losses = [], [], []
            fit_correct, fit_seen, updates = 0, 0, 0
            for start in range(0, len(order), width):
                fraction = (epoch + start / max(len(order), 1)) / count
                warmup = cfg["training"]["warmup_fraction"]
                multiplier = (
                    max(0.01, fraction / warmup)
                    if fraction < warmup
                    else 0.5
                    * (1 + math.cos(math.pi * (fraction - warmup) / (1 - warmup)))
                )
                if start % effective == 0:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = param_group["base_lr"] * multiplier
                    optimizer.zero_grad(set_to_none=True)
                batch = [fit_groups[keys[i]] for i in order[start : start + width]]
                cap = cfg["train_assets_per_group"]
                batch = [
                    [
                        assets[(epoch + seed + j) % len(assets)]
                        for j in range(min(cap, len(assets)))
                    ]
                    for assets in batch
                ]
                with torch.autocast(
                    device_type=device,
                    dtype=torch.bfloat16,
                    enabled=device == "cuda",
                ):
                    predictions = [
                        prediction(
                            model,
                            extractor,
                            assets,
                            device,
                            cfg["train_window_limit"],
                        )
                        for assets in batch
                    ]
                truth = torch.tensor(
                    [labels.index(assets[0]["label_id"]) for assets in batch],
                    device=device,
                )
                logits = torch.stack([p["logits"] for p in predictions]).float()
                embedding = torch.stack([p["embedding"] for p in predictions]).float()
                class_weight = class_weights(
                    labels,
                    frequencies,
                    device,
                    cfg["training"].get("normalise_class_weights", False),
                )
                values = F.cross_entropy(
                    logits,
                    truth,
                    weight=class_weight,
                    label_smoothing=cfg["training"]["label_smoothing"],
                    reduction="none",
                )
                values = (
                    values
                    * len(order)
                    / len(keys)
                    / torch.tensor(
                        [occurrences[keys[i]] for i in order[start : start + width]],
                        device=device,
                    )
                )
                if new_mass:
                    replay_weight = torch.tensor(
                        [
                            len(keys)
                            * (
                                cfg["learning"]["replay_new_fraction"] / new_mass
                                if assets[0].get("feedback_id")
                                else cfg["learning"]["replay_old_fraction"] / old_mass
                            )
                            for assets in batch
                        ],
                        device=device,
                    )
                    values = values * replay_weight
                loss = (
                    values.mean() * cfg["training"]["loss_weights"]["performance_raag"]
                )
                classification_losses.append(float(values.mean().detach()))
                fit_correct += int((logits.argmax(-1) == truth).sum())
                fit_seen += len(batch)
                contrastive = supervised_contrastive(
                    embedding,
                    truth,
                    cfg["training"]["contrastive_temperature"],
                    [assets[0]["evidence_group"] for assets in batch],
                )
                contrastive_losses.append(float(contrastive.detach()))
                loss = (
                    loss
                    + cfg["training"]["loss_weights"]["supervised_contrastive"]
                    * contrastive
                )
                loss = (
                    loss
                    + torch.stack(
                        [task_loss(p, annotations, cfg) for p in predictions]
                    ).mean()
                )
                if cfg["training"]["loss_weights"]["augmentation_consistency"]:
                    row, original = predictions[0]["assets"][0]
                    views, _ = extractor.load(
                        extractor.receipt_path(row["file_checksum"]),
                        device,
                        cfg["train_window_limit"],
                    )
                    with torch.autocast(
                        device_type=device,
                        dtype=torch.bfloat16,
                        enabled=device == "cuda",
                    ):
                        augmented = model(masked_view(views))["embedding"].float()
                    loss = loss + cfg["training"]["loss_weights"][
                        "augmentation_consistency"
                    ] * (
                        1
                        - F.cosine_similarity(
                            augmented[None],
                            original["embedding"].detach().float()[None],
                        ).mean()
                    )
                if teacher_models:
                    distillation = []
                    temperature = cfg["training"]["continual_distillation_temperature"]
                    indices = [labels.index(label) for label in teacher_labels]
                    for assets, student in zip(batch, predictions):
                        if assets[0]["label_id"] not in teacher_labels:
                            continue
                        with torch.inference_mode():
                            target_logits = torch.stack(
                                [
                                    prediction(
                                        teacher_model,
                                        extractor,
                                        assets,
                                        device,
                                        cfg["train_window_limit"],
                                    )["logits"]
                                    for teacher_model in teacher_models
                                ]
                            ).mean(0)
                        target_probabilities = F.softmax(
                            target_logits.float() / temperature, -1
                        ).clone()
                        distillation.append(
                            F.kl_div(
                                F.log_softmax(
                                    student["logits"][indices].float() / temperature,
                                    -1,
                                ),
                                target_probabilities,
                                reduction="sum",
                            )
                            * temperature**2
                        )
                    if distillation:
                        loss = (
                            loss
                            + cfg["training"]["continual_distillation_weight"]
                            * torch.stack(distillation).mean()
                        )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                step_groups = min(
                    effective, len(order) - (start // effective) * effective
                )
                (loss * len(batch) / step_groups).backward()
                if (start + len(batch)) % effective == 0 or start + len(batch) == len(
                    order
                ):
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        cfg["training"]["gradient_clip_norm"],
                        error_if_nonfinite=True,
                    )
                    optimizer.step()
                    updates += 1
                losses.append(float(loss.detach()))
                if (start // width) % 10 == 0:
                    print(
                        f"seed={seed} epoch={epoch + 1} groups={start + len(batch)}/{len(order)} loss={losses[-1]:.4f}",
                        flush=True,
                    )
            selected_scores = score(model, extractor, selection, device)
            result = metrics(selected_scores, labels)
            if result["known_groups"] == 0 and not cfg.get("fixed_epoch_refit"):
                raise ValueError("Selection contains no trained identities")
            if cfg.get("fixed_epoch_refit"):
                result["scope"] = (
                    "Fixed epochs selected before refit; no selection/calibration/test scoring"
                )
            key = (
                (epoch + 1, epoch + 1, 0)
                if cfg.get("fixed_epoch_refit")
                else (
                    result["macro_recall"],
                    result["accuracy"],
                    -float(
                        np.mean(
                            [
                                -np.log(
                                    np.clip(
                                        softmax(r["logits"])[labels.index(r["truth"])],
                                        1e-12,
                                        1,
                                    )
                                )
                                for r in selected_scores
                                if r["truth"] in labels
                            ]
                        )
                    ),
                )
            )
            if key > best:
                best, stale = key, 0
                atomic_torch(
                    folder / "best.pt",
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                )
            else:
                stale += 1
            if contrastive_enabled and not any(v > 0 for v in contrastive_losses):
                raise ValueError(
                    "Contrastive term never became positive; refuse a silently inactive recipe"
                )
            result.update(
                epoch=epoch + 1,
                training_loss=float(np.mean(losses)),
                classification_loss=float(np.mean(classification_losses)),
                sampled_training_accuracy=fit_correct / fit_seen,
                optimizer_updates=updates,
                contrastive_loss=float(np.mean(contrastive_losses)),
                contrastive_active_batches=sum(v > 0 for v in contrastive_losses),
                scheduled_groups=len(order),
                unique_fit_groups=len(set(schedule)),
            )
            history.append(result)
            atomic_torch(
                checkpoint,
                {
                    "identity": identity,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best": list(best),
                    "history": history,
                    "stale": stale,
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state()
                    if device == "cuda"
                    else torch.get_rng_state(),
                },
            )
            save_json(folder / "history.json", history)
            print(f"seed={seed} epoch={epoch + 1} {result}", flush=True)
            if stale >= cfg["training"]["early_stop_patience"]:
                break
        model.load_state_dict(
            torch.load(folder / "best.pt", weights_only=True, map_location=device)
        )
        records.append(
            {
                "seed": seed,
                "weights": str(folder / "best.pt"),
                "sha256": file_hash(folder / "best.pt"),
                "parameters": sum(p.numel() for p in model.parameters()),
                "selection": metrics(
                    score(model, extractor, selection, device), labels
                ),
            }
        )
    names = dict(registry.names)
    names.update({r["label_id"]: r["label"] for r in extra or []})
    release = {
        "version": cfg["version"],
        "identity": identity,
        "labels": labels,
        "names": {k: names[k] for k in labels},
        "models": records,
        "config": cfg,
        "feature_protocol": extractor.protocol,
        "registry_identity": registry.identity,
        "roster_sha256": file_hash(base / "roster.json"),
        "source_hashes": sources(),
        "task_support": task_support(annotations, registry),
        "smoke": cfg["smoke"],
        "limited_experiment": bool(cfg.get("episode_manifest") or cfg["smoke"]),
        "calibration": {
            "temperature": 1.0,
            "status": "not_fitted",
            "acceptance_enabled": False,
        },
        "fit_groups": sorted(fit_groups),
        "selection_groups": sorted(selection),
        "learning_ids": [r["feedback_id"] for r in extra or []],
        "extra_rows": extra or [],
    }
    save_json(base / "release.json", release)
    save_json(
        base / "COMPLETE",
        {"identity": identity, "release_sha256": file_hash(base / "release.json")},
    )
    return release


def load(cfg, base=None, device="cpu"):
    base = Path(base) if base else output(cfg) / "models"
    release = json.loads((base / "release.json").read_text())
    marker = json.loads((base / "COMPLETE").read_text())
    if file_hash(base / "release.json") != marker["release_sha256"]:
        raise ValueError("Release manifest corruption")
    if file_hash(base / "roster.json") != release["roster_sha256"]:
        raise ValueError("Fitting/selection roster corruption")
    for path, expected in release["source_hashes"].items():
        if file_hash(ROOT / path) != expected:
            raise ValueError(
                "Fitted runtime source drift; use original snapshot/new release"
            )
    if release["config"] != cfg:
        raise ValueError("Runtime settings differ from fitted release")
    models = []
    for row in release["models"]:
        if file_hash(row["weights"]) != row["sha256"]:
            raise ValueError("Model payload checksum mismatch")
        model = Hierarchy(cfg["perception"], len(release["labels"])).to(device).eval()
        model.load_state_dict(
            torch.load(row["weights"], weights_only=True, map_location=device)
        )
        models.append(model)
    return models, release


def calibration_record(logits, truths, labels, alpha=0.1):
    if not len(logits) or any(t not in labels for t in truths):
        raise ValueError("Known calibration identities required")
    y = np.asarray([labels.index(t) for t in truths])
    fit = minimize_scalar(
        lambda x: (
            -np.log(
                np.clip(softmax(logits / np.exp(x))[np.arange(len(y)), y], 1e-12, 1)
            ).mean()
        ),
        bounds=(-2, 4),
        method="bounded",
    )
    temperature = float(np.exp(fit.x))
    residual = 1 - softmax(logits / temperature)[np.arange(len(y)), y]
    rank = int(np.ceil((len(y) + 1) * (1 - alpha)))
    return {
        "temperature": temperature,
        "conformal_quantile": float(np.sort(residual)[rank - 1])
        if rank <= len(y)
        else 1.0,
        "groups": len(y),
        "class_support": dict(Counter(truths)),
        "status": "development_fit_only",
        "acceptance_enabled": False,
        "reason": "No independent policy-validation/release-audit support",
    }
