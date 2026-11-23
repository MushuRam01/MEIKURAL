import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.encoders.mert import pool_features, prepare_waveform, select_device

spec = importlib.util.spec_from_file_location(
    "audit_saraga", ROOT / "AI_system/audit_misc_tmp_scripts/audit_saraga.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        select_device("cuda")


def test_waveform_policy():
    cfg = json.loads((ROOT / "AI_system/configs/encoder.json").read_text())
    x = np.sin(np.arange(48000) * 0.02).astype("float32") * 0.05
    mono, gain = prepare_waveform(np.column_stack([x, x]), 48000, cfg)
    assert len(mono) == 24000
    assert gain == 1
    loud, gain = prepare_waveform(x * 100, 48000, cfg)
    assert gain < 1 and np.abs(loud).max() <= 0.990001
    for invalid in [np.zeros(24000), np.array([np.nan]), np.ones(10)]:
        with pytest.raises(ValueError):
            prepare_waveform(invalid, 24000, cfg)


def test_pooling_excludes_padding_and_retains_order():
    first = torch.arange(12, dtype=torch.float32).reshape(1, 6, 2)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    result = pool_features((first, first * 2), mask, [1, 2], 2, 1)
    modified = first.clone()
    modified[:, 5] = 100000
    repeat = pool_features((modified, modified * 2), mask, [1, 2], 2, 1)
    np.testing.assert_array_equal(result["summary"], repeat["summary"])
    assert result["trajectory"].shape == (3, 4)
    np.testing.assert_array_equal(result["trajectory_valid_duration_s"], [1, 1, 0.5])
    assert np.linalg.norm(result["summary"]) == pytest.approx(1)


def test_fingerprint_candidate_screen():
    rng = np.random.default_rng(2026)
    x = rng.integers(0, 2**32, 300, dtype=np.uint32)
    y = rng.integers(0, 2**32, 300, dtype=np.uint32)
    assert audit.near_error(x, x, 8, 100) == 0
    assert audit.near_error(x, y, 8, 100) > 0.3


def test_readonly_audio_audit_and_corrupt_file(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "tone.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=1",
            str(path),
        ],
        check=True,
    )
    cfg = json.loads((ROOT / "AI_system/configs/audit.json").read_text())
    (source / "tone.json").write_text(
        json.dumps({"mbid": "fixture", "raags": [], "artists": []})
    )
    out = tmp_path / "out"
    (out / "fingerprints").mkdir(parents=True)
    before = audit.checksum(path)
    row = audit.inspect_audio(path, source, out, cfg)
    assert row["decode_ok"] and row["duration_seconds"] == pytest.approx(1)
    assert "missing_raag_label" in row["notes"]
    assert audit.checksum(path) == before
    bad = source / "bad.mp3"
    bad.write_bytes(b"not an audio file")
    row = audit.inspect_audio(bad, source, out, cfg)
    assert not row["decode_ok"]
    assert any(s.startswith("probe_failed:") for s in row["notes"])
