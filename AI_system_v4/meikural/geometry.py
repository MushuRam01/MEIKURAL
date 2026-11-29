"""Version-bound original-space geometry and fitting-only row maps."""

import gc
import json

import numpy as np
import torch

from meikural.common import file_hash, gpu_inference, models_root, save_json
from meikural.encoder import pool
from meikural.preprocessing import atomic_npz, load_payload
from meikural.training import embedding_health, encode_chunks, load_release, records


def index_release(state, dimension, store=None):
    folder = models_root() / f"D{dimension}"
    model, run, marker = load_release(folder, state)
    if run["scope"] != "full_development":
        raise ValueError("Smoke models cannot publish reference spaces")
    destination = folder / "index.npz"
    metadata = folder / "index.json"
    if metadata.exists():
        meta = json.loads(metadata.read_text())
        if (
            meta["checkpoint_sha256"] != marker["checkpoint_sha256"]
            or file_hash(destination) != meta["array_sha256"]
        ):
            raise ValueError("Index identity/corruption mismatch")
        return meta
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    rows = records(state, {"fit"})
    pv = []
    pids = []
    cv = []
    cids = []
    cpids = []
    timestamps = []
    with torch.inference_mode():
        for row in rows:
            if not row["prepared_chunks"]:
                continue
            chunks = row["prepared_chunks"]
            vectors = encode_chunks(model, chunks, device, verify=False, store=store)
            pv.append(
                pool(vectors, [c["overlap_weight_seconds"] for c in chunks])
                .cpu()
                .numpy()
            )
            pids.append(row["performance_id"])
            cv.extend(vectors.cpu().numpy())
            cids.extend(c["chunk_id"] for c in chunks)
            cpids.extend([row["performance_id"]] * len(chunks))
            timestamps.extend([[c["start_seconds"], c["end_seconds"]] for c in chunks])
    atomic_npz(
        destination,
        performance_vectors=np.asarray(pv),
        performance_ids=np.asarray(pids),
        chunk_vectors=np.asarray(cv),
        chunk_ids=np.asarray(cids),
        chunk_performance_ids=np.asarray(cpids),
        chunk_intervals=np.asarray(timestamps),
    )
    meta = {
        "space_id": f"D{dimension}-" + marker["checkpoint_sha256"][:16],
        "dimension": dimension,
        "checkpoint_sha256": marker["checkpoint_sha256"],
        "protocol": state["protocol"],
        "dataset": state["header"]["identity"],
        "array_sha256": file_hash(destination),
        "rows": len(pids),
        "chunks": len(cids),
        "health": embedding_health(pv),
        "metric": "cosine",
        "references": "fitting_only",
        "roster": {r["performance_id"]: r["audio_sha256"] for r in rows},
    }
    save_json(metadata, meta)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


class Geometry:
    def __init__(self, registry):
        self.registry = registry
        self.state = registry.state

    def spaces(self):
        result = []
        baseline = self.state["folder"] / "fitting_baseline.json"
        if baseline.exists():
            meta = json.loads(baseline.read_text())
            if meta.get("status") == "ready":
                result.append(
                    {
                        "choice": "melodic",
                        "space_id": meta["space_id"],
                        "dimension": meta["dimension"],
                        "kind": "training_free",
                    }
                )
        for folder in sorted((models_root()).glob("D*")):
            if not (folder / "index.json").exists():
                continue
            try:
                model, run, marker = load_release(folder, self.state)
                del model
                if run["scope"] != "full_development":
                    continue
                meta = json.loads((folder / "index.json").read_text())
                if (
                    meta["checkpoint_sha256"] != marker["checkpoint_sha256"]
                    or file_hash(folder / "index.npz") != meta["array_sha256"]
                ):
                    raise ValueError("Index mismatch")
                result.append(
                    {
                        "choice": folder.name,
                        "space_id": meta["space_id"],
                        "dimension": run["dimension"],
                        "kind": "trained_cnn",
                    }
                )
            except (ValueError, OSError, KeyError):
                continue
        return result

    def memory(self, space):
        choices = {s["choice"]: s for s in self.spaces()}
        by_id = {s["space_id"]: s for s in choices.values()}
        selected = choices.get(space, by_id.get(space))
        if selected is None:
            raise FileNotFoundError(
                "Selected encoder/reference space is not trained/indexed yet"
            )
        if selected["choice"] == "melodic":
            folder = self.state["folder"]
            meta = json.loads((folder / "fitting_baseline.json").read_text())
            arrays = load_payload(folder / "fitting_baseline.npz", meta["sha256"])
        else:
            folder = models_root() / selected["choice"]
            meta = json.loads((folder / "index.json").read_text())
            arrays = load_payload(folder / "index.npz", meta["array_sha256"])
        for pid in arrays["performance_ids"]:
            row = self.state["by_id"].get(str(pid))
            if (
                not row
                or row["role"] != "fit"
                or not row["eligible_for_reference_index"]
            ):
                raise ValueError("Nonfitting reference in index")
        return selected, arrays, meta

    @gpu_inference
    def encode(self, pid, space, start=None, end=None):
        selected, _, _ = self.memory(space)
        receipt, folder = self.registry.receipt(pid)
        if selected["choice"] == "melodic":
            if start is None:
                data = load_payload(
                    folder / "contour.npz", receipt["files"]["contour.npz"]
                )
                return data["descriptor"], data["descriptor_valid"]
            from meikural.preprocessing import melodic_descriptor

            data = load_payload(folder / "contour.npz", receipt["files"]["contour.npz"])
            keep = (data["time_s"] >= start) & (data["time_s"] < end)
            track = {
                k: data[k][keep]
                for k in ("time_s", "pitch_hz", "confidence", "voiced", "block_id")
            }
            described = melodic_descriptor(
                track,
                receipt["tonic"]["hz"],
                self.state["settings"]["baseline"],
                self.state["settings"]["pitch"],
            )
            return described["descriptor"], described["descriptor_valid"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, _ = load_release(
            models_root() / selected["choice"], self.state, device
        )
        try:
            with torch.inference_mode():
                if start is None:
                    chunks = []
                    known = {c["chunk_id"]: c for c in self.registry.chunk_map[pid]}
                    for entry in receipt["chunks"]:
                        if entry["status"] == "ready":
                            chunks.append(
                                dict(
                                    known[entry["chunk_id"]],
                                    feature_path=folder / entry["path"],
                                    feature_sha256=entry["sha256"],
                                )
                            )
                    vectors = encode_chunks(model, chunks, device)
                else:
                    from scripts.prepare_dataset import chunks_for

                    from STFT_trial.src.ver1.preprocessing.features import (
                        normalize,
                        spectrogram,
                    )

                    self.registry.interval(pid, start, end)
                    if receipt["tonic"]["hz"] is None:
                        raise ValueError("Global tonic unavailable for CNN")
                    audio, _ = self.registry.audio(pid, start, end)
                    chunks = chunks_for(pid, len(audio), self.state["cfg"])
                    values = []
                    for chunk in chunks:
                        real = normalize(
                            audio[chunk["start_sample"] : chunk["end_sample"]],
                            self.state["cfg"]["audio"],
                        )
                        matrix = spectrogram(
                            np.pad(real, (0, chunk["right_padding_samples"])),
                            receipt["tonic"]["hz"],
                            self.state["cfg"],
                        )
                        mask = np.arange(1292) < chunk["valid_stft_frame_interval"][1]
                        matrix[:, ~mask] = 0
                        tensor = torch.from_numpy(
                            matrix.astype(np.float16).astype(np.float32)
                        )[None, None].to(device)
                        values.append(
                            model(tensor, torch.from_numpy(mask)[None].to(device))[0][0]
                        )
                    if not values:
                        raise ValueError(
                            "CNN passage requires at least five real seconds"
                        )
                    vectors = torch.stack(values)
                vector = (
                    pool(vectors, [c["overlap_weight_seconds"] for c in chunks])
                    .cpu()
                    .numpy()
                )
        finally:
            model.to("cpu")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return vector, np.ones(1, bool)

    def nearest(self, pid, space, k=10, chunk_id=None, interval=None):
        if not 1 <= k <= 30:
            raise ValueError("k must be1..30")
        selected, data, _meta = self.memory(space)
        query = self.registry.row(pid)
        if (
            query["role"] == "query"
            and query.get("duplicate_screen_dataset_identity")
            != self.state["header"]["identity"]
        ):
            raise ValueError(
                "Query duplicate screen belongs to another dataset snapshot; re-register it"
            )
        start = end = None
        if interval:
            start, end = interval
        if chunk_id:
            c = next(
                (c for c in self.registry.chunk_map[pid] if c["chunk_id"] == chunk_id),
                None,
            )
            if not c:
                raise ValueError("Unknown query chunk")
            start, end = c["start_seconds"], c["end_seconds"]
        vector, valid = self.encode(pid, space, start, end)
        use_chunks = bool(chunk_id or interval)
        field = "chunk" if use_chunks else "performance"
        vectors = data[field + "_vectors"]
        ids = data[field + "_ids"]
        parents = data["chunk_performance_ids"] if use_chunks else ids
        scores = np.full(len(vectors), -np.inf)
        for i, (v, ref_pid) in enumerate(zip(vectors, parents)):
            row = self.registry.row(str(ref_pid))
            if (
                row["parent_group_id"] == query["parent_group_id"]
                or row["audio_sha256"] == query["audio_sha256"]
                or row["parent_group_id"] in query.get("duplicate_parent_groups", [])
            ):
                continue
            a, b = vector, v
            if selected["choice"] == "melodic":
                shared = valid & data[field + "_valid_blocks"][i]
                if not shared[:2].all():
                    continue
                mask = np.repeat(shared, [120, 3, 144])
                a, b = a[mask], b[mask]
            scores[i] = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        result = []
        for i in np.argsort(-scores):
            if not np.isfinite(scores[i]) or len(result) >= k:
                break
            row = self.registry.row(str(parents[i]))
            if file_hash(row["source_path"]) != row["audio_sha256"]:
                raise ValueError(
                    "Selected reference audio changed; index provenance invalid"
                )
            entry = {
                "id": str(ids[i]),
                "performance_id": str(parents[i]),
                "parent_group_id": row["parent_group_id"],
                "label_id": row["label_id"],
                "label_name": row["label_name"],
                "cosine": float(scores[i]),
                "artist_ids": row["artist_ids"],
            }
            if use_chunks:
                c = next(
                    c
                    for c in self.registry.chunk_map[str(parents[i])]
                    if c["chunk_id"] == str(ids[i])
                )
                entry["interval_seconds"] = [c["start_seconds"], c["end_seconds"]]
            result.append(entry)
        return {
            "space_id": selected["space_id"],
            "neighbours": result,
            "distinct_parents": len({r["parent_group_id"] for r in result}),
            "interpretation": "comparative similarity, not probability",
            "query_duplicate_screen": query.get(
                "duplicate_screen_status", "canonical registry parent and checksum"
            ),
        }
