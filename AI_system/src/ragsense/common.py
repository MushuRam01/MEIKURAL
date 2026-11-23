"""Local configuration and atomic artifact utilities."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing_")
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_json(path, value):
    atomic_text(
        path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def write_rows(path, rows):
    atomic_text(
        path,
        "".join(
            json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            for r in rows
        ),
    )


def load_config(path=None):
    config = json.loads(
        Path(path or ROOT / "AI_system/configs/pipeline.json").read_text()
    )
    if (
        config["sample_rate"] <= 0
        or not 0 < config["stride_seconds"] <= config["window_seconds"]
    ):
        raise ValueError("Invalid audio window settings")
    if set(config["ood_validation_labels"]) & set(config["ood_test_labels"]):
        raise ValueError("OOD validation and test identities must be distinct")
    return config
