import json
from pathlib import Path

from ragsense.common import ROOT, digest, file_hash, read_rows, save_json, write_rows

__all__ = [
    "ROOT",
    "config",
    "digest",
    "feature_protocol",
    "file_hash",
    "output",
    "read_rows",
    "save_json",
    "write_rows",
]


def config(path=None):
    return json.loads(
        Path(path or ROOT / "AI_system_v2/configs/system.json").read_text()
    )


def output(cfg):
    return ROOT / cfg["artifact_root"]


def feature_protocol(cfg):
    import importlib.metadata

    return digest(
        {
            "settings": cfg["features"],
            "code": file_hash(Path(__file__).with_name("features.py")),
            "essentia": importlib.metadata.version("essentia"),
            "numpy": importlib.metadata.version("numpy"),
            "melody_adapter": file_hash(
                ROOT / "AI_system/src/ragsense/music/melody.py"
            ),
            "decoder": file_hash(ROOT / "AI_system/src/ragsense/audio/stream.py"),
        }
    )
