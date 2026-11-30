"""Small synthetic receipts/indexes exercise extension contracts without model downloads."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from meikural import pretrained
from meikural.common import file_hash
from meikural.spaces import Geometry


@pytest.fixture
def native(tmp_path, monkeypatch):
    cfg = copy.deepcopy(pretrained.settings())
    for spec in cfg["models"].values():
        spec["dimension"] = 2
    monkeypatch.setattr(pretrained, "settings", lambda: cfg)
    monkeypatch.setattr(pretrained, "artifacts", lambda: tmp_path)
    monkeypatch.setattr(
        pretrained, "location", lambda choice, state: (tmp_path / choice, "fixture", {})
    )
    monkeypatch.setattr("meikural.geometry.Geometry.spaces", lambda self: [])
    rows = []
    chunks = {}
    for pid in ("A", "B", "Q"):
        source = tmp_path / (pid + ".source")
        source.write_bytes(pid.encode())
        row = {
            "performance_id": pid,
            "source_path": str(source),
            "audio_sha256": file_hash(source),
            "duration_seconds": 5.0,
            "role": "query" if pid == "Q" else "fit",
            "parent_group_id": pid,
            "label_id": pid,
            "label_name": pid,
            "artist_ids": [],
            "eligible_for_fitting": pid != "Q",
            "eligible_for_reference_index": pid != "Q",
            "provided_tonic": {"hz": 999999},
        }
        rows.append(row)
        chunks[pid] = [
            {
                "chunk_id": "c" + pid,
                "start_seconds": 0.0,
                "end_seconds": 5.0,
                "valid_seconds": 5.0,
                "overlap_weight_seconds": 5.0,
            }
        ]
    by_id = {r["performance_id"]: r for r in rows}
    state = {
        "rows": rows[:2],
        "by_id": by_id,
        "header": {"identity": "dataset"},
        "folder": tmp_path / "music",
        "chunks": chunks,
    }
    registry = SimpleNamespace(
        state=state, rows=by_id, chunk_map=chunks, row=lambda pid: by_id[pid]
    )

    def interval(pid, start, end):
        if not 0 <= start < end <= 5 or end - start > 120:
            raise ValueError("Invalid interval")

    registry.interval = interval
    monkeypatch.setattr(
        pretrained,
        "decode",
        lambda row: np.full(
            120000, 1 if row["performance_id"] != "B" else -1, np.float32
        ),
    )

    class FakeEncoder:
        calls = 0

        def __init__(self, choice):
            pass

        def encode(self, audio, **kwargs):
            type(self).calls += 1
            return pretrained.unit([audio.mean(), 1])

        def close(self):
            pass

    monkeypatch.setattr(pretrained, "NativeEncoder", FakeEncoder)
    return registry, Geometry(registry), FakeEncoder


@pytest.mark.parametrize("choice", pretrained.CHOICES)
def test_complete_fitting_index_shared_tools_and_parent_exclusion(native, choice):
    registry, geo, backend = native
    meta = pretrained.build_index(registry, choice, progress=lambda _: None)
    assert meta["rows"] == 2 and meta["chunks"] == 2
    assert backend.calls == 2
    assert len(pretrained.load_index(registry, choice)[0]["performance_ids"]) == 2
    pretrained.build_index(registry, choice, progress=lambda _: None)
    assert backend.calls == 2
    monkey = pytest.MonkeyPatch()
    monkey.setattr(torch.cuda, "is_available", lambda: False)
    try:
        neighbours = geo.nearest("A", choice, k=1)["neighbours"]
        assert neighbours[0]["performance_id"] == "B"
        z, valid = geo.encode("A", choice, 0.0, 5.0)
        assert valid.all() and np.allclose(z, pretrained.unit([1, 1]))
        assert geo.encoder_info(choice)["classifier"] is False
    finally:
        monkey.undo()


def test_partial_failed_index_cannot_be_published_or_used(native):
    registry, geo, _ = native
    source = registry.row("B")["source_path"]
    __import__("pathlib").Path(source).write_text("changed")
    with pytest.raises(ValueError, match="Source audio changed"):
        pretrained.build_index(registry, "muq", progress=lambda _: None)
    folder, _, _ = pretrained.location("muq", registry.state)
    assert not (folder / "COMPLETE.json").exists()
    with pytest.raises(FileNotFoundError):
        geo.memory("muq")


def test_recording_tamper_and_role_drift_are_refused(native):
    registry, _, _ = native
    pretrained.build_index(registry, "muq", progress=lambda _: None)
    folder, expected = pretrained.feature_location(registry, "A", "muq")
    (folder / "vectors.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        pretrained.read_features(folder, expected, 2)
    registry.row("B")["role"] = "selection"
    with pytest.raises(ValueError, match="roster"):
        pretrained.load_index(registry, "muq")
    with pytest.raises(ValueError, match="Protected"):
        pretrained.validate_row(dict(registry.row("A"), role="sealed_test"))


def test_no_reference_index_keeps_encoding_capability_explicit(native):
    _, geo, _ = native
    assert geo.encoder_info("culturemert")["weights_ready"]
    assert not geo.encoder_info("culturemert")["index_ready"]
    with pytest.raises(FileNotFoundError, match="index not built"):
        geo.memory("culturemert")


def test_unpadded_context_partition_and_duration_pooling(monkeypatch):
    # Exercise real partition/pooling code with a tiny deterministic tensor model.
    original = pretrained.NativeEncoder
    # Other fixtures restore the class after their own patches.
    backend = original.__new__(original)
    backend.choice = "muq"
    backend.cfg = copy.deepcopy(pretrained.settings())
    backend.cfg["models"]["muq"]["dimension"] = 2
    seen = []

    class TensorModel:
        def __call__(self, x, **kwargs):
            seen.append(x.shape[-1])
            values = torch.stack([x.mean(1), torch.ones(len(x))], dim=1)
            return SimpleNamespace(last_hidden_state=values[:, None, :])

    backend.model = TensorModel()
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    audio = np.linspace(0, 1, round(5.1 * 24000), dtype=np.float32)
    contexts = {}
    value = backend.encode(audio, contexts=contexts)
    assert sum(seen) == len(audio) and max(seen) <= 120000 and len(seen) == 2
    np.testing.assert_allclose(value, pretrained.unit([audio.mean(), 1]), atol=1e-6)
    backend.encode(audio, contexts=contexts)
    assert len(seen) == 2
    with pytest.raises(ValueError, match="at least one"):
        backend.encode(audio[:10])


def test_long_recording_requires_explicit_preparation(native, monkeypatch):
    registry, geo, backend = native
    registry.row("Q")["duration_seconds"] = 3000.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(FileNotFoundError, match="Long recording requires"):
        geo.encode("Q", "culturemert")
    assert backend.calls == 0


@pytest.mark.parametrize("choice", pretrained.CHOICES)
@pytest.mark.parametrize("exit_code", [0, 7])
def test_encoder_scripts_are_scoped_and_propagate_errors(tmp_path, choice, exit_code):
    import os
    import shutil
    import subprocess

    from meikural.common import ROOT

    scripts = tmp_path / "AI_system_v4/scripts"
    scripts.mkdir(parents=True)
    name = f"encode_{choice}.sh"
    shutil.copyfile(ROOT / "AI_system_v4/scripts" / name, scripts / name)
    python = tmp_path / ".venv/bin/python3"
    python.parent.mkdir(parents=True)
    python.write_text(
        '#!/usr/bin/env bash\necho RUN "$@"\necho fixture-stderr >&2\nexit "$ENCODER_TEST_EXIT"\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(scripts / name)],
        cwd="/",
        env=dict(os.environ, ENCODER_TEST_EXIT=str(exit_code)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == exit_code
    logs = list((tmp_path / f"AI_system_v4/artifacts/logs/{choice}").glob("*.log"))
    assert len(logs) == 1
    text = logs[0].read_text()
    assert f"index --encoder {choice} --all" in text
    assert "fixture-stderr" in text
    assert ("prepare-selection" in text) == (exit_code == 0)
