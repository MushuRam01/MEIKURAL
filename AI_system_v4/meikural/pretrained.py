"""Frozen raw-audio encoders, explicit caches and complete fitting-only indexes."""

import gc
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from ragsense.audio.stream import blocks, decoder_version
from scripts.prepare_dataset import writer

from meikural.common import ROOT, artifacts, digest, file_hash, save_json
from meikural.preprocessing import atomic_npz

CHOICES = ("culturemert", "muq")
_CHECKED = {}


def settings():
    return json.loads((ROOT / "AI_system_v4/configs/pretrained.json").read_text())


def checked(path, expected):
    path = Path(path)
    stat = path.stat()
    identity = (
        str(path.resolve()),
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    if _CHECKED.get(identity) != expected:
        if file_hash(path) != expected:
            raise ValueError("Pretrained payload checksum mismatch: " + str(path))
        _CHECKED[identity] = expected


def weights_folder(choice):
    if choice not in CHOICES:
        raise ValueError("Unknown pretrained encoder")
    return artifacts() / "pretrained_weights" / choice


def download(choice):
    from huggingface_hub import snapshot_download

    spec = settings()["models"][choice]
    folder = weights_folder(choice)
    with writer(folder / ".download.lock"):
        snapshot_download(
            spec["model_id"],
            revision=spec["revision"],
            local_dir=folder,
            allow_patterns=[
                "*.json",
                "*.py",
                "model.safetensors",
                "README.md",
                "LICENSE*",
            ],
        )
        files = {
            p.name: file_hash(p)
            for p in sorted(folder.iterdir())
            if p.is_file() and p.name not in ("verified.json", ".download.lock")
        }
        marker = {"model": spec, "files": files}
        destination = folder / "verified.json"
        if destination.exists() and json.loads(destination.read_text()) != marker:
            raise ValueError("Pinned pretrained snapshot changed")
        save_json(destination, marker)
    return verify_weights(choice)


def verify_weights(choice):
    folder = weights_folder(choice)
    marker = json.loads((folder / "verified.json").read_text())
    if (
        marker["model"] != settings()["models"][choice]
        or "model.safetensors" not in marker["files"]
    ):
        raise ValueError("Unexpected pretrained model snapshot")
    for name, sha in marker["files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe snapshot filename")
        checked(folder / name, sha)
    return marker


def protocol(choice, state):
    cfg = settings()
    cfg = {k: v for k, v in cfg.items() if k != "models"} | {
        "model": cfg["models"][choice]
    }
    packages = {
        p: importlib.metadata.version(p)
        for p in ("torch", "transformers", "numpy", "torchaudio", "huggingface_hub")
    }
    code = {
        str(p.relative_to(ROOT)): file_hash(p)
        for p in (
            Path(__file__),
            ROOT / "AI_system_v4/meikural/spaces.py",
            ROOT / "AI_system/src/ragsense/audio/stream.py",
        )
    }
    if choice == "muq":
        import muq

        packages.update(
            {p: importlib.metadata.version(p) for p in ("muq", "einops", "easydict")}
        )
        code.update(
            {
                "muq/" + str(p.relative_to(Path(muq.__file__).parent)): file_hash(p)
                for p in Path(muq.__file__).parent.rglob("*.py")
            }
        )
    identity = {
        "settings": cfg,
        "packages": packages,
        "code": code,
        "weights": verify_weights(choice),
        "dataset": state["header"]["identity"],
        "decoder": decoder_version(),
        "device": "cuda",
        "valid_duration": "unpadded evenly partitioned contexts; one-sample final decode tolerance",
    }
    return digest(identity), identity


def location(choice, state):
    identity, details = protocol(choice, state)
    return artifacts() / "pretrained" / choice / identity, identity, details


def unit(vector):
    vector = np.asarray(vector, np.float32)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Invalid pretrained vector")
    return vector / norm


class NativeEncoder:
    def __init__(self, choice):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Pretrained_v1 numerical protocol requires CUDA; cached vectors remain readable"
            )
        self.choice = choice
        self.cfg = settings()
        verify_weights(choice)
        folder = weights_folder(choice)
        if choice == "culturemert":
            from transformers import AutoFeatureExtractor, AutoModel

            self.processor = AutoFeatureExtractor.from_pretrained(
                folder, local_files_only=True, trust_remote_code=True
            )
            self.model, loading = AutoModel.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=True,
                attn_implementation="eager",
                dtype=torch.float32,
                output_loading_info=True,
            )
            if any(
                loading.get(k)
                for k in (
                    "missing_keys",
                    "unexpected_keys",
                    "mismatched_keys",
                    "error_msgs",
                )
            ):
                raise ValueError(
                    "CultureMERT checkpoint did not load exactly: " + str(loading)
                )
            if (
                self.processor.sampling_rate != self.cfg["sample_rate"]
                or self.processor.do_normalize
            ):
                raise ValueError("Unexpected CultureMERT preprocessing")
        else:
            from muq import MuQ

            self.model = MuQ.from_pretrained(
                str(folder), local_files_only=True, strict=True
            )
        self.model = self.model.eval().requires_grad_(False).cuda()

    def encode(self, audio, offset=0, contexts=None):
        audio = np.asarray(audio, np.float32)
        sr = self.cfg["sample_rate"]
        if (
            audio.ndim != 1
            or not np.isfinite(audio).all()
            or len(audio) < self.cfg["minimum_seconds"] * sr
        ):
            raise ValueError(
                "Pretrained passage requires at least one finite real second"
            )
        # Equal partitions avoid a tiny padded tail; no padding reaches either encoder.
        pieces = np.array_split(
            np.arange(len(audio)),
            int(np.ceil(len(audio) / (sr * self.cfg["context_seconds"]))),
        )
        vectors, durations = [], []
        for indices in pieces:
            lo, hi = int(indices[0]), int(indices[-1]) + 1
            key = (offset + lo, offset + hi)
            if contexts is not None and key in contexts:
                value = contexts[key]
            else:
                x = torch.from_numpy(audio[lo:hi].copy())[None].cuda()
                with torch.inference_mode():
                    if self.choice == "culturemert":
                        out = self.model(
                            input_values=x,
                            attention_mask=torch.ones_like(x, dtype=torch.long),
                        )
                    else:
                        out = self.model(x, output_hidden_states=False)
                    value = out.last_hidden_state[0].float().mean(0).cpu().numpy()
                if (
                    value.shape != (self.cfg["models"][self.choice]["dimension"],)
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("Unexpected pretrained output shape/value")
                if contexts is not None:
                    contexts[key] = value
            vectors.append(value)
            durations.append((hi - lo) / sr)
        return unit(np.average(vectors, axis=0, weights=durations))

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def validate_row(row):
    if row["role"].startswith("sealed") or row["role"] in ("quarantine", "unlabelled"):
        raise ValueError(
            "Protected/nonadmitted source cannot enter ordinary pretrained preparation"
        )
    if file_hash(row["source_path"]) != row["audio_sha256"]:
        raise ValueError("Source audio changed")


def read_features(folder, expected, dimension):
    marker = json.loads((folder / "COMPLETE.json").read_text())
    checked(folder / "receipt.json", marker["receipt_sha256"])
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["identity"] != expected:
        raise ValueError("Pretrained recording identity mismatch")
    checked(folder / "vectors.npz", receipt["array_sha256"])
    with np.load(folder / "vectors.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    vectors = arrays["chunk_vectors"]
    if (
        vectors.ndim != 2
        or vectors.shape != (len(arrays["chunk_ids"]), dimension)
        or len(set(arrays["chunk_ids"])) != len(vectors)
        or not np.isfinite(vectors).all()
        or arrays["performance_vector"].shape != (dimension,)
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        or not np.isclose(np.linalg.norm(arrays["performance_vector"]), 1, atol=1e-5)
    ):
        raise ValueError("Invalid pretrained recording arrays")
    return arrays, receipt


def feature_location(registry, pid, choice):
    row = registry.row(pid)
    root, identity, _ = location(choice, registry.state)
    expected = digest([identity, row["audio_sha256"], registry.chunk_map[pid]])
    return root / "recordings" / pid, expected


def decode(row):
    audio = np.concatenate(list(blocks(row["source_path"], settings()["sample_rate"])))
    expected = round(row["duration_seconds"] * settings()["sample_rate"])
    if abs(len(audio) - expected) > 1:
        raise ValueError("Pretrained continuous decode duration drift")
    return audio


def prepare(registry, pid, choice, backend=None, progress=print):
    row = registry.row(pid)
    validate_row(row)
    folder, expected = feature_location(registry, pid, choice)
    dimension = settings()["models"][choice]["dimension"]
    with writer(folder / ".lock"):
        if (folder / "COMPLETE.json").exists():
            return read_features(folder, expected, dimension)
        if __import__("shutil").disk_usage(artifacts()).free < 10 * 2**30:
            raise OSError("Pretrained extraction disk reserve reached")
        audio = decode(row)
        own = backend is None
        backend = backend or NativeEncoder(choice)
        try:
            chunks = registry.chunk_map[pid]
            contexts, vectors = {}, []
            sr = settings()["sample_rate"]
            for i, chunk in enumerate(chunks):
                lo, hi = (
                    round(chunk[k] * sr) for k in ("start_seconds", "end_seconds")
                )
                vectors.append(
                    backend.encode(
                        audio[lo : min(hi, len(audio))], offset=lo, contexts=contexts
                    )
                )
                if i == 0 or (i + 1) % 32 == 0:
                    progress(f"{choice}: {pid}: encoded {i + 1}/{len(chunks)} chunks")
            matrix = np.asarray(vectors, np.float32)
            weights = [c["overlap_weight_seconds"] for c in chunks]
            pooled = unit(np.average(matrix, axis=0, weights=weights))
            validate_row(row)
            atomic_npz(
                folder / "vectors.npz",
                chunk_vectors=matrix,
                chunk_ids=np.asarray([c["chunk_id"] for c in chunks]),
                performance_vector=pooled,
                intervals=np.asarray(
                    [[c["start_seconds"], c["end_seconds"]] for c in chunks]
                ),
                overlap_weights=np.asarray(weights),
                valid_seconds=np.asarray([c["valid_seconds"] for c in chunks]),
            )
            receipt = {
                "identity": expected,
                "array_sha256": file_hash(folder / "vectors.npz"),
                "source_sha256": row["audio_sha256"],
                "chunks": len(chunks),
                "actual_decoded_samples": len(audio),
                "sample_rate": sr,
                "real_contexts": len(contexts),
                "padding_samples": 0,
                "supplied_tonic_used": False,
            }
            save_json(folder / "receipt.json", receipt)
            save_json(
                folder / "COMPLETE.json",
                {"receipt_sha256": file_hash(folder / "receipt.json")},
            )
            return read_features(folder, expected, dimension)
        finally:
            if own:
                backend.close()


def fitting_roster(state):
    rows = [r for r in state["rows"] if r["role"] == "fit"]
    if not rows or any(
        not r["eligible_for_fitting"] or not r["eligible_for_reference_index"]
        for r in rows
    ):
        raise ValueError("Invalid fitting eligibility")
    if {r["parent_group_id"] for r in rows} & {
        r["parent_group_id"] for r in state["rows"] if r["role"] != "fit"
    }:
        raise ValueError("Fitting parent overlaps nonfitting roles")
    return rows


def load_index(registry, choice):
    folder, identity, _ = location(choice, registry.state)
    marker = json.loads((folder / "COMPLETE.json").read_text())
    checked(folder / "index.json", marker["metadata_sha256"])
    meta = json.loads((folder / "index.json").read_text())
    if (
        meta["protocol"] != identity
        or meta["dataset"] != registry.state["header"]["identity"]
    ):
        raise ValueError("Pretrained index protocol/dataset mismatch")
    rows = fitting_roster(registry.state)
    roster = {r["performance_id"]: r["audio_sha256"] for r in rows}
    if meta["roster"] != roster:
        raise ValueError("Pretrained fitting roster changed")
    checked(folder / "index.npz", meta["array_sha256"])
    with np.load(folder / "index.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    expected_chunks = {
        c["chunk_id"] for row in rows for c in registry.chunk_map[row["performance_id"]]
    }
    if (
        set(arrays["performance_ids"]) != set(roster)
        or set(arrays["chunk_ids"]) != expected_chunks
    ):
        raise ValueError("Incomplete/nonfitting pretrained index")
    expected_map = {
        c["chunk_id"]: (row["performance_id"], [c["start_seconds"], c["end_seconds"]])
        for row in rows
        for c in registry.chunk_map[row["performance_id"]]
    }
    if len(arrays["performance_ids"]) != len(roster) or len(arrays["chunk_ids"]) != len(
        expected_chunks
    ):
        raise ValueError("Duplicate pretrained index rows")
    if arrays["chunk_intervals"].shape != (len(expected_chunks), 2) or len(
        arrays["chunk_performance_ids"]
    ) != len(expected_chunks):
        raise ValueError("Invalid pretrained chunk row map")
    for cid, pid, interval in zip(
        arrays["chunk_ids"], arrays["chunk_performance_ids"], arrays["chunk_intervals"]
    ):
        expected_pid, expected_interval = expected_map[str(cid)]
        if pid != expected_pid or not np.allclose(
            interval, expected_interval, atol=1e-6, rtol=0
        ):
            raise ValueError("Pretrained chunk identity/timestamp mismatch")
    for prefix in ("performance", "chunk"):
        v = arrays[prefix + "_vectors"]
        if (
            v.shape != (len(arrays[prefix + "_ids"]), meta["dimension"])
            or not np.isfinite(v).all()
            or not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid pretrained index vectors")
    if not set(arrays["chunk_performance_ids"]) <= set(roster):
        raise ValueError("Nonfitting chunk parent")
    return arrays, meta


def build_index(registry, choice, progress=print):
    folder, identity, details = location(choice, registry.state)
    with writer(folder / ".index.lock"):
        if (folder / "COMPLETE.json").exists():
            return load_index(registry, choice)[1]
        rows = fitting_roster(registry.state)
        backend = NativeEncoder(choice)
        pv, cv, pids, cids, cpids, times = [], [], [], [], [], []
        try:
            for i, row in enumerate(rows):
                arrays, _ = prepare(
                    registry,
                    row["performance_id"],
                    choice,
                    backend=backend,
                    progress=lambda message: None,
                )
                pv.append(arrays["performance_vector"])
                cv.extend(arrays["chunk_vectors"])
                pids.append(row["performance_id"])
                cids.extend(arrays["chunk_ids"])
                cpids.extend([row["performance_id"]] * len(arrays["chunk_ids"]))
                times.extend(arrays["intervals"])
                progress(f"{choice}: prepared {i + 1}/{len(rows)} fitting assets")
                save_json(
                    folder / "status.json",
                    {"state": "running", "prepared": i + 1, "selected": len(rows)},
                )
        except (ValueError, RuntimeError, OSError) as error:
            save_json(
                folder / "status.json",
                {
                    "state": "failed",
                    "prepared": len(pids),
                    "selected": len(rows),
                    "error": str(error),
                },
            )
            raise
        finally:
            backend.close()
        atomic_npz(
            folder / "index.npz",
            performance_vectors=np.asarray(pv),
            performance_ids=np.asarray(pids),
            chunk_vectors=np.asarray(cv),
            chunk_ids=np.asarray(cids),
            chunk_performance_ids=np.asarray(cpids),
            chunk_intervals=np.asarray(times),
        )
        meta = {
            "space_id": choice + "-" + identity[:16],
            "protocol": identity,
            "dataset": registry.state["header"]["identity"],
            "dimension": settings()["models"][choice]["dimension"],
            "array_sha256": file_hash(folder / "index.npz"),
            "rows": len(rows),
            "chunks": len(cids),
            "references": "fitting_only",
            "kind": "frozen_pretrained",
            "roster": {r["performance_id"]: r["audio_sha256"] for r in rows},
            "extraction": details,
            "pretraining_overlap": "unknown; source-domain exposure is not independent validation",
        }
        save_json(folder / "index.json", meta)
        save_json(
            folder / "COMPLETE.json",
            {"metadata_sha256": file_hash(folder / "index.json")},
        )
        save_json(
            folder / "status.json",
            {"state": "complete", "prepared": len(rows), "selected": len(rows)},
        )
        return load_index(registry, choice)[1]
