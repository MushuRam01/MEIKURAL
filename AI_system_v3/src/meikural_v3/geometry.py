"""Canonical-seed passage geometry, training-only memory and bounded plot tools."""

import io
import json
from pathlib import Path

import numpy as np
import torch

from meikural_v3.common import (
    digest,
    file_hash,
    freeze_json,
    output,
    save_npz,
    verified_npz,
    writer,
)


def descriptors(model, windows, progress=None):
    rows = []
    with torch.inference_mode():
        for window in windows:
            if progress:
                progress("Mapping passage geometry")
            value = model([window])
            rows.append(
                {
                    "start_s": float(window["start_s"]),
                    "end_s": float(window["end_s"]),
                    "embedding": value["embedding"].float().cpu().tolist(),
                }
            )
    return rows


def build_geometry(cfg, base=None):
    from meikural_v3.data import Registry
    from meikural_v3.features import Features
    from meikural_v3.training import load

    device = cfg.get("evaluation_device", "cpu")
    base = Path(base) if base else output(cfg) / "models"
    models, release = load(cfg, base, device="cpu")
    model = models[0].to(device)
    del models
    registry, rows, vectors = Registry(cfg), [], []
    reader = Features(cfg, registry)
    folder = base / "geometry"
    with writer(folder / ".writer.lock"):
        if (folder / "index.json").exists():
            return load_geometry(cfg, release["identity"], base)[0]
        roster = json.loads((base / "roster.json").read_text())
        fit_rows = [r for assets in roster["fit"].values() for r in assets]
        fit_rows = [r for r in fit_rows if r["evidence_group"] in release["fit_groups"]]
        if {r["evidence_group"] for r in fit_rows} != set(release["fit_groups"]):
            raise ValueError("Passage memory lacks a fitted parent")
        for i, row in enumerate(fit_rows):
            if row["evidence_group"] not in release["fit_groups"]:
                raise ValueError("Unfitted source cannot enter passage memory")
            path = folder / "receipts" / (digest(row["inventory_id"]) + ".json")
            if path.exists():
                receipt = json.loads(path.read_text())
                if (
                    receipt["release"] != release["identity"]
                    or receipt["checksum"] != row["file_checksum"]
                ):
                    raise ValueError("Passage receipt identity drift")
                contexts = receipt["contexts"]
            else:
                windows, _ = reader.load(
                    reader.receipt_path(row["file_checksum"]), device
                )
                contexts = descriptors(model, windows)
                freeze_json(
                    path,
                    {
                        "release": release["identity"],
                        "checksum": row["file_checksum"],
                        "contexts": contexts,
                    },
                )
            for j, context in enumerate(contexts):
                vectors.append(context["embedding"])
                rows.append(
                    {
                        "chunk_id": f"{row['inventory_id']}:{j}",
                        "asset_id": row["inventory_id"],
                        "group": row["evidence_group"],
                        "checksum": row["file_checksum"],
                        "label_id": row["label_id"],
                        "label": release["names"][row["label_id"]],
                        "start_s": context["start_s"],
                        "end_s": context["end_s"],
                        "role": "fit",
                    }
                )
            print(f"Passage memory {i + 1}/{len(fit_rows)}", flush=True)
        save_npz(folder / "vectors.npz", vectors=np.asarray(vectors, np.float32))
        return freeze_json(
            folder / "index.json",
            {
                "release": release["identity"],
                "seed": release["models"][0]["seed"],
                "space": "canonical_first_seed_single_context",
                "feature_protocol": reader.protocol,
                "payload_sha256": file_hash(folder / "vectors.npz"),
                "rows": rows,
            },
        )


def load_geometry(cfg, release_id, base=None):
    folder = (Path(base) if base else output(cfg) / "models") / "geometry"
    meta = json.loads((folder / "index.json").read_text())
    if meta["release"] != release_id or any(
        row["role"] != "fit" for row in meta["rows"]
    ):
        raise ValueError("Passage index release/eligibility mismatch")
    vectors = verified_npz(folder / "vectors.npz", meta["payload_sha256"])["vectors"]
    if vectors.ndim != 2 or len(vectors) != len(meta["rows"]):
        raise ValueError("Passage index shape mismatch")
    return meta, vectors


def neighbours(vector, vectors, rows, origin, limit):
    z = np.asarray(vector, float)
    scores = np.clip(vectors @ z / max(np.linalg.norm(z), 1e-12), -1, 1)
    selected, parents = [], set()
    for i in np.argsort(-scores, kind="stable"):
        row = rows[i]
        if (
            row["checksum"] == origin["file_checksum"]
            or row["group"] == origin["evidence_group"]
            or row["group"] in parents
        ):
            continue
        parents.add(row["group"])
        selected.append(
            dict(
                row,
                cosine=float(scores[i]),
                angle_degrees=float(np.degrees(np.arccos(scores[i]))),
            )
        )
        if len(selected) == limit:
            break
    return selected


def project(reference, query, dimensions=None):
    reference, query = np.asarray(reference, float), np.asarray(query, float)
    if (
        reference.ndim != 2
        or query.ndim != 2
        or reference.shape[1] != query.shape[1]
        or not np.isfinite(reference).all()
        or not np.isfinite(query).all()
    ):
        raise ValueError("Finite compatible reference/query matrices required")
    if dimensions is not None:
        if len(set(dimensions)) != 2 or any(
            type(x) is not int or not 0 <= x < reference.shape[1] for x in dimensions
        ):
            raise ValueError("Choose two distinct valid coordinates")
        return reference[:, dimensions], query[:, dimensions], None
    centre = reference.mean(0)
    _, values, axes = np.linalg.svd(reference - centre, full_matrices=False)
    if len(axes) < 2:
        raise ValueError("PCA needs at least two reference examples")
    ratio = float((values[:2] ** 2).sum() / max((values**2).sum(), 1e-12))
    return (reference - centre) @ axes[:2].T, (query - centre) @ axes[:2].T, ratio


class Geometry:
    def __init__(self, engine, analysis):
        self.engine, self.analysis = engine, analysis
        self.private = engine.saved(analysis["analysis_id"], private=True)
        self.contexts = self.private.get("contexts", [])

    def timeline(self):
        if not self.contexts:
            raise ValueError("No trained passage geometry available")
        meta, vectors = load_geometry(
            self.engine.cfg, self.analysis["release_id"], self.engine.base
        )
        result = []
        for context in self.contexts:
            matches = neighbours(
                context["embedding"], vectors, meta["rows"], self.private["origin"], 3
            )
            result.append(
                {
                    "start_s": context["start_s"],
                    "end_s": context["end_s"],
                    "neighbours": matches,
                }
            )
        return result

    def inspect(self, args):
        start, end = args["start_s"], args["end_s"]
        if not 0 <= start < end <= self.analysis["duration_s"]:
            raise ValueError("Invalid inspection interval")
        mode = args["view"]
        if mode == "spectrogram":
            from ragsense.audio.segments import segment
            from scipy.signal import stft

            end = min(end, start + 60)
            audio = segment(self.private["path"], start, end, 24000)
            frequency, _, spectrum = stft(audio, fs=24000, nperseg=1024, noverlap=768)
            energy = np.abs(spectrum).mean(1)
            return {
                "kind": mode,
                "start_s": start,
                "end_s": end,
                "rms": float(np.sqrt(np.mean(audio.astype(float) ** 2))),
                "spectral_centroid_hz": float(
                    (frequency @ energy) / max(energy.sum(), 1e-12)
                ),
                "peak_frequency_hz": float(frequency[int(energy.argmax())]),
                "interpretation": "Spectral energy display, not a raag or vocal detector",
            }
        meta, vectors = load_geometry(
            self.engine.cfg, self.analysis["release_id"], self.engine.base
        )
        selected = [
            c for c in self.contexts if c["start_s"] < end and c["end_s"] > start
        ]
        if not selected:
            raise ValueError("No passage in requested interval")
        if mode == "neighbours":
            # Return actual passages, avoiding an interval mean that invents a new position.
            chosen = selected[int(args.get("passage_index", 0)) % len(selected)]
            return {
                "kind": mode,
                "passage": {k: chosen[k] for k in ("start_s", "end_s")},
                "matches": neighbours(
                    chosen["embedding"],
                    vectors,
                    meta["rows"],
                    self.private["origin"],
                    args.get("limit", 3),
                ),
            }
        if mode == "trajectory":
            values = [
                r for r in self.timeline() if r["start_s"] < end and r["end_s"] > start
            ]
            indices = np.linspace(0, len(values) - 1, min(6, len(values))).astype(int)
            return {
                "kind": mode,
                "total_passages": len(values),
                "passages": [values[i] for i in indices],
                "interpretation": "Compare different timestamps before describing a temporal change; different neighbours of one passage show ambiguity, not change",
            }
        indices = np.linspace(0, len(vectors) - 1, min(64, len(vectors))).astype(int)
        selected = [
            selected[i]
            for i in np.linspace(0, len(selected) - 1, min(24, len(selected))).astype(
                int
            )
        ]
        reference, query, ratio = project(
            vectors[indices],
            [c["embedding"] for c in selected],
            args["dimensions"] if mode == "dimensions" else None,
        )
        return {
            "kind": mode,
            "reference_ids": [meta["rows"][i]["chunk_id"] for i in indices],
            "reference_xy": reference.tolist(),
            "query_xy": query.tolist(),
            "explained_variance": ratio,
            "interpretation": "Projection for inspection; neighbours computed in original dimensions",
        }

    def image(self, args):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        if args["view"] == "spectrogram":
            from ragsense.audio.segments import segment

            start, end = args["start_s"], args["end_s"]
            if not 0 <= start < end <= self.analysis["duration_s"]:
                raise ValueError("Invalid plot interval")
            end = min(end, start + 60)
            audio = segment(self.private["path"], start, end, 24000)
            ax.specgram(audio, NFFT=1024, Fs=24000, noverlap=768, xextent=(start, end))
            ax.set_ylim(0, 4000)
            ax.set(
                xlabel="Time (s)",
                ylabel="Frequency (Hz)",
                title="STFT energy — not musical annotation",
            )
        else:
            data = self.inspect(args)
            if args["view"] not in ("pca", "dimensions"):
                plt.close(fig)
                raise ValueError("Choose PCA, dimensions or spectrogram for an image")
            x, y = np.asarray(data["reference_xy"]), np.asarray(data["query_xy"])
            ax.scatter(x[:, 0], x[:, 1], s=12, alpha=0.4, label="Fitting references")
            ax.plot(
                y[:, 0], y[:, 1], "o-", color="#be531f", label="Query in time order"
            )
            ax.legend()
            ax.set_title("Passage projection — use full-space distances for neighbours")
        stream = io.BytesIO()
        fig.savefig(stream, format="png", dpi=120)
        plt.close(fig)
        stream.seek(0)
        return stream
