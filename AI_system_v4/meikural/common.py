import json
from functools import wraps
from pathlib import Path

from ragsense.common import digest, file_hash, read_rows, save_json

ROOT = Path(__file__).resolve().parents[2]


def config():
    return json.loads((ROOT / "AI_system_v4/configs/system.json").read_text())


def artifacts():
    path = ROOT / config()["artifact_root"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_root():
    return artifacts() / "models" / config()["version"]


def gpu_inference(fn):
    @wraps(fn)
    def guarded(*args, **kwargs):
        import torch

        from meikural.llm import resident_model_owns_gpu

        if not torch.cuda.is_available() or resident_model_owns_gpu():
            return fn(*args, **kwargs)
        from scripts.prepare_dataset import writer

        with writer(artifacts() / ".gpu.lock"):
            return fn(*args, **kwargs)

    return guarded


def music_state():
    from scripts.prepare_music import load_inputs

    from meikural.preprocessing import protocol

    settings = json.loads((ROOT / config()["music_config"]).read_text())
    source, rows, chunks, cfg, header = load_inputs(settings)
    identity, _ = protocol(settings, cfg)
    return {
        "settings": settings,
        "source": source,
        "rows": rows,
        "by_id": {r["performance_id"]: r for r in rows},
        "chunks": chunks,
        "cfg": cfg,
        "header": header,
        "protocol": identity,
        "folder": ROOT / settings["output"] / identity,
    }


def safe_id(value):
    import re

    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,180}", value):
        raise ValueError("Invalid registry ID")
    return value


def numerical_sources():
    return {
        p.name: file_hash(p)
        for p in (ROOT / "AI_system_v4/meikural").glob("*.py")
        if p.name in ("encoder.py", "training.py", "preprocessing.py", "geometry.py")
    }


def json_safe(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


__all__ = [
    "ROOT",
    "artifacts",
    "config",
    "digest",
    "file_hash",
    "gpu_inference",
    "json_safe",
    "models_root",
    "music_state",
    "numerical_sources",
    "read_rows",
    "safe_id",
    "save_json",
]
