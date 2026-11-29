"""Inspect completed pilot artifacts; optional isolated fit-only memorisation test."""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / p) for p in ("AI_system_v3/src", "AI_system_v2/src", "AI_system/src")
]

import numpy as np
import torch
from meikural_v3.common import config, save_json
from meikural_v3.controls import mean_embedding
from meikural_v3.features import Features
from meikural_v3.model import Hierarchy
from meikural_v3.training import load
from torch.nn import functional as F


def vector_stats(vectors):
    z = np.asarray(vectors, dtype=float)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError("Finite two-dimensional diagnostic vectors required")
    norms = np.linalg.norm(z, axis=1)
    unit = z / np.maximum(norms[:, None], 1e-12)
    pairs = (unit @ unit.T)[np.triu_indices(len(z), 1)]
    return {
        "examples": len(z),
        "mean_dimension_std": float(z.std(0).mean()),
        "mean_vector_norm": float(np.linalg.norm(unit.mean(0))),
        "pair_cosine_min": float(pairs.min()) if len(pairs) else None,
        "pair_cosine_mean": float(pairs.mean()) if len(pairs) else None,
    }


def report_predictions(report, labels, names):
    if any(len(row["logits"]) != len(labels) for row in report["rows"]):
        raise ValueError("Prediction/class-map dimensions disagree")
    counts = Counter(labels[int(np.argmax(row["logits"]))] for row in report["rows"])
    return {
        "groups": report["groups"],
        "top1": report["top1"],
        "top3": report.get("top3"),
        "macro_recall": report["macro_recall"],
        "failures": len(report["failures"]),
        "prediction_counts": {names[k]: v for k, v in counts.items()},
        "all_truth_ids_in_fit": all(row["truth"] in labels for row in report["rows"]),
        "vectors": vector_stats([row["embedding"] for row in report["rows"]])
        if report["rows"]
        else None,
    }


def reader_for(cfg, release):
    # Reuse the cache reader without its constructor's protocol-file write.
    reader = object.__new__(Features)
    reader.cfg, reader.protocol, reader._verified = cfg, release["feature_protocol"], {}
    reader.folder = (
        ROOT
        / cfg.get("feature_cache_root", cfg["artifact_root"] + "/features")
        / reader.protocol
    )
    return reader


def asset_for(rows, seed, epoch):
    return rows[(seed + epoch - 1) % len(rows)]


def input_stats(window):
    valid = window["valid"][0]
    result = {}
    for key, rate in (("acoustic", 1), ("melody", 4), ("rhythm", 4)):
        mask = valid.repeat_interleave(rate)[: window[key].shape[1]]
        x = window[key][0, mask].float().cpu().numpy()
        assert len(x) and np.isfinite(x).all()
        result[key] = {
            "frames": len(x),
            "rms": float(np.sqrt(np.mean(x**2))),
            "mean_temporal_std": float(x.std(0).mean()),
            "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        }
    result["valid_fraction"] = float(valid.float().mean())
    result["voiced_confidence_fraction"] = float(
        (window["melody"][0, :, 3] > 0).float().mean()
    )
    return result


def inspect_model(model, windows):
    fusion = []

    def capture(module, inputs, logits):
        packet = inputs[0]
        reliability = packet[..., -3:]
        valid = reliability.any(-1)
        weights = torch.softmax(logits.float().masked_fill(reliability <= 0, -1e4), -1)
        width = model.c["d_model"]
        fusion.append(
            {
                "weights": weights[valid].mean(0).cpu().tolist(),
                "stream_norms": [
                    float(
                        packet[..., i * width : (i + 1) * width][valid]
                        .float()
                        .norm(dim=-1)
                        .mean()
                    )
                    for i in range(3)
                ],
            }
        )

    handle = model.fusion_gate.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            out = model(windows)
    finally:
        handle.remove()
    return out["embedding"].float().cpu().numpy(), fusion


def overfit_check(cfg, reader, roster, seed, steps, device):
    by_label = defaultdict(list)
    for group, rows in sorted(roster["fit"].items()):
        by_label[rows[0]["label_id"]].append((group, rows))
    chosen = [label for label in sorted(by_label) if len(by_label[label]) >= 2][:2]
    if len(chosen) != 2:
        raise ValueError(
            "Sanity check needs two fitting classes with two distinct parents each"
        )
    examples, targets, groups = [], [], []
    for index, label in enumerate(chosen):
        for group, rows in by_label[label][:2]:
            asset = asset_for(rows, seed, 1)
            assert asset["role"] == "fit"
            examples.append(
                reader.load(reader.receipt_path(asset["file_checksum"]), device, 1)[0]
            )
            targets.append(index)
            groups.append(group)
    assert len(set(groups)) == 4
    torch.manual_seed(seed)
    model = Hierarchy(cfg["perception"], 2).to(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0)
    truth = torch.tensor(targets, device=device)
    curve = []
    for step in range(steps + 1):
        logits = torch.stack([model(w)["logits"] for w in examples]).float()
        loss = F.cross_entropy(logits, truth)
        accuracy = float((logits.argmax(-1) == truth).float().mean())
        if step % 10 == 0 or step == steps:
            curve.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "fitting_accuracy": accuracy,
                }
            )
            print("Tiny fit-only check:", curve[-1], flush=True)
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        assert torch.isfinite(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    return {
        "scope": "Four fitting examples, two classes; memorisation sanity check only, no generalisation metric",
        "groups": groups,
        "curve": curve,
        "weights_saved_or_activated": False,
        "objective": "Unweighted classification only, dropout off; isolates basic learnability, not production recipe",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(
            ROOT / "AI_system_v3/artifacts/raag_v3_002_pilot_all_known/config.json"
        ),
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--overfit-steps", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.overfit_steps <= 300:
        raise ValueError("Use 0–300 isolated sanity-check updates")
    torch.set_num_threads(4)
    cfg = config(args.config)
    if cfg["perception"].get("mert_lora", {}).get("enabled"):
        raise ValueError("This bounded diagnostic is for the frozen-MERT pilot")
    base = ROOT / cfg["artifact_root"]
    models, release = load(cfg, base / "models", args.device)
    model = models[0]
    roster = json.loads((base / "models/roster.json").read_text())
    labels, names = release["labels"], release["names"]
    history = json.loads(
        (base / f"models/seed_{release['models'][0]['seed']}/history.json").read_text()
    )
    best = max(history, key=lambda r: (r["macro_recall"], r["accuracy"], -r["epoch"]))
    report = {
        "scope": "Diagnostic only; official saved whole-parent reports plus bounded first-context probes",
        "analysis_device": args.device,
        "history": history,
        "selected_epoch": best["epoch"],
        "estimated_optimizer_updates": sum(
            math.ceil(
                r["scheduled_groups"]
                / cfg["training"]["effective_batch_recording_groups"]
            )
            for r in history
        ),
        "evaluations": {},
        "protected_final_or_external_queries": False,
    }
    prediction_rows = []
    for path in sorted((base / "models/evaluation").glob("*.json")):
        value = json.loads(path.read_text())
        report["evaluations"][value["role"]] = report_predictions(value, labels, names)
        for row in value["rows"]:
            order = np.argsort(-np.asarray(row["logits"]), kind="stable")
            prediction_rows.append(
                [
                    value["role"],
                    row["group"],
                    names[row["truth"]],
                    names[labels[order[0]]],
                    " | ".join(names[labels[i]] for i in order[:3]),
                ]
            )
    report["control_reports"] = [
        json.loads(p.read_text()) for p in sorted((base / "controls").glob("*.json"))
    ]
    report["role_checks"] = {
        "fit_selection_group_overlap": len(
            set(roster["fit"]) & set(roster["selection"])
        ),
        "fit_selection_checksum_overlap": len(
            {r["file_checksum"] for rows in roster["fit"].values() for r in rows}
            & {
                r["file_checksum"]
                for rows in roster["selection"].values()
                for r in rows
            }
        ),
    }
    samples = []
    for role in ("fit", "selection"):
        seen = set()
        for group, rows in sorted(roster[role].items()):
            if rows[0]["label_id"] in seen:
                continue
            seen.add(rows[0]["label_id"])
            samples.append(
                (
                    role,
                    group,
                    asset_for(rows, release["models"][0]["seed"], best["epoch"]),
                )
            )
            if len(seen) == 3:
                break
    reader = reader_for(cfg, release)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(release["models"][0]["seed"])
        fresh = Hierarchy(cfg["perception"], len(labels)).to(args.device).eval()
    trained_vectors, fresh_vectors, raw_vectors = [], [], []
    report["sampled_inputs"] = []
    for role, group, row in samples:
        windows, _ = reader.load(
            reader.receipt_path(row["file_checksum"]), args.device, 1
        )
        z, fusion = inspect_model(model, windows)
        initial, _ = inspect_model(fresh, windows)
        cpu_windows = [
            {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in w.items()}
            for w in windows
        ]
        raw_vectors.append(mean_embedding(cpu_windows))
        trained_vectors.append(z)
        fresh_vectors.append(initial)
        report["sampled_inputs"].append(
            {
                "role": role,
                "group": group,
                "label": names[row["label_id"]],
                "input": input_stats(windows[0]),
                "trained_fusion": fusion,
            }
        )
    report["bounded_vector_comparison"] = {
        "raw_MERT_means": vector_stats(raw_vectors),
        "fresh_hierarchy": vector_stats(fresh_vectors),
        "trained_hierarchy": vector_stats(trained_vectors),
    }
    report["modality_embedding_norms"] = (
        model.modality_embeddings.weight.detach().float().norm(dim=-1).cpu().tolist()
    )
    initial_state, fitted_state = fresh.state_dict(), model.state_dict()
    report["weight_changes_from_initialisation"] = {
        key: float(
            (fitted_state[key].float() - initial_state[key].float())
            .square()
            .mean()
            .sqrt()
        )
        for key in (
            "acoustic_projection.weight",
            "fusion_gate.weight",
            "modality_embeddings.weight",
            "embedding_projection.0.weight",
            "known_class_weights.weight",
        )
    }
    if args.overfit_steps:
        report["isolated_overfit_check"] = overfit_check(
            cfg, reader, roster, cfg["seed"], args.overfit_steps, args.device
        )
    output = (
        ROOT
        / "AI_system_v3/artifacts/diagnostics"
        / cfg["version"]
        / str(time.time_ns())
    )
    output.mkdir(parents=True)
    save_json(output / "report.json", report)
    with (output / "predictions.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["role", "group", "truth", "prediction", "top3"])
        writer.writerows(prediction_rows)
    for role, metrics in report["evaluations"].items():
        print(role, json.dumps(metrics))
    print("Vector comparison:", json.dumps(report["bounded_vector_comparison"]))
    print(
        "Selected epoch:",
        best["epoch"],
        "Estimated optimizer updates:",
        report["estimated_optimizer_updates"],
    )
    print("Report:", output / "report.json")
    print("Predictions:", output / "predictions.csv")
    print(
        "No original data, runtime settings, completed reports or model weights were changed."
    )


if __name__ == "__main__":
    main()
