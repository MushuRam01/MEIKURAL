"""Download only the pinned encoder snapshot and record source/checkpoint integrity."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]


def main():
    cfg = json.loads((ROOT / "AI_system/configs/encoder.json").read_text())
    directory = ROOT / cfg["local_model_dir"]
    snapshot_download(
        cfg["model_id"],
        revision=cfg["revision"],
        local_dir=directory,
        allow_patterns=["*.json", "*.py", "*.md", "LICENSE", "*.safetensors"],
    )
    hashes = {}
    for path in sorted(directory.iterdir()):
        if path.suffix in {".py", ".json"} and path.name != "snapshot_provenance.json":
            with path.open("rb") as stream:
                hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = json.loads((directory / "weights_manifest.json").read_text())
    weight = directory / manifest["filename"]
    with weight.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != manifest["sha256"] or weight.stat().st_size != manifest["bytes"]:
        raise ValueError("Downloaded encoder weight integrity check failed")
    marker = {
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "source_sha256": hashes,
        "weights_sha256": actual,
        "license": "CC-BY-NC-4.0",
    }
    (directory / "snapshot_provenance.json").write_text(
        json.dumps(marker, indent=2) + "\n"
    )
    print(json.dumps(marker, indent=2))


if __name__ == "__main__":
    main()
