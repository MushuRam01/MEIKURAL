"""Capture the small-model implementation used for a fitted release, without environment secrets."""

import importlib.metadata
from pathlib import Path

from ragsense.common import ROOT, file_hash, save_json


def capture(folder):
    source = ROOT / "AI_system/src/ragsense"
    target = Path(folder) / "source_snapshot"
    hashes = {}
    for path in sorted(source.rglob("*.py")):
        relative = path.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        hashes[str(relative)] = file_hash(destination)
    save_json(
        target / "manifest.json",
        {
            "sha256": hashes,
            "packages": {
                p: importlib.metadata.version(p)
                for p in [
                    "torch",
                    "torchaudio",
                    "numpy",
                    "scipy",
                    "transformers",
                    "essentia",
                    "Flask",
                ]
            },
        },
    )
    return hashes
