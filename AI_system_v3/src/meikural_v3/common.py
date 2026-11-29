import importlib.metadata
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from ragsense.common import ROOT, digest, file_hash, read_rows, save_json, write_rows

__all__ = ["ROOT", "digest", "file_hash", "read_rows", "save_json", "write_rows"]


def config(path=None):
    runtime = json.loads(
        Path(path or ROOT / "AI_system_v3/configs/system.json").read_text()
    )
    cfg = json.loads((ROOT / runtime["design_config"]).read_text())
    cfg.update(runtime)
    if not 0 < cfg["audio"]["stride_seconds"] <= cfg["audio"]["window_seconds"]:
        raise ValueError("Invalid window/stride")
    if (cfg["audio"]["window_seconds"], cfg["audio"]["stride_seconds"]) != (30, 15):
        raise ValueError(
            "The admitted V3 feature adapter requires 30s windows / 15s stride"
        )
    if cfg["encoder"] != "mert":
        raise ValueError("This admitted profile requires the pinned MERT encoder")
    if cfg["training"]["adapter_trial"]["enabled_initially"] and not cfg[
        "perception"
    ].get("mert_lora", {}).get("enabled"):
        raise ValueError(
            "Encoder adapters require a separately admitted implementation/profile"
        )
    if cfg["perception"].get("phrase_mode", "fixed") not in (
        "fixed",
        "learned_experimental",
    ):
        raise ValueError("Unknown phrase segmentation mode")
    if (
        cfg["perception"].get("phrase_mode") == "learned_experimental"
        and not cfg["reviewed_annotations"]
    ):
        raise ValueError(
            "Learned phrase experiments require reviewed boundary supervision"
        )
    return cfg


def output(cfg):
    path = (ROOT / cfg["artifact_root"]).resolve()
    if not path.is_relative_to((ROOT / "AI_system_v3/artifacts").resolve()):
        raise ValueError("V3 writes must remain under AI_system_v3/artifacts")
    path.mkdir(parents=True, exist_ok=True)
    return path


def packages():
    return {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "scipy", "essentia", "Flask")
    }


def sources():
    paths = sorted((ROOT / "AI_system_v3/src/meikural_v3").glob("*.py"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def freeze_json(path, value):
    path = Path(path)
    value = json.loads(json.dumps(value, allow_nan=False))
    with writer(path.with_suffix(path.suffix + ".lock")):
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError("Frozen artifact differs; use a new version: " + str(path))
        save_json(path, value)
    return value


@contextmanager
def writer(path):
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another writer owns this operation") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not arrays or any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Empty/nonfinite numeric payload")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def verified_npz(path, checksum):
    if file_hash(path) != checksum:
        raise ValueError("Numeric payload checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        result = {k: data[k] for k in data.files}
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite payload")
    return result
