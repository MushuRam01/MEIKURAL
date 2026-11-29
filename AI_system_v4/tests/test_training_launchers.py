"""Check isolated launchers without starting extraction, fitting or a real GPU job."""

import json
import os
import shutil
import subprocess
import sys

import pytest
import torch
from meikural import pipeline, training
from meikural.common import ROOT


@pytest.mark.parametrize("dimension", [128, 256, 512, 1024])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_launcher_selects_one_encoder_logs_and_preserves_failure(
    tmp_path, dimension, exit_code
):
    scripts = tmp_path / "AI_system_v4/scripts"
    scripts.mkdir(parents=True)
    name = f"train_d{dimension}.sh"
    shutil.copyfile(ROOT / "AI_system_v4/scripts" / name, scripts / name)
    python = tmp_path / ".venv/bin/python3"
    python.parent.mkdir(parents=True)
    python.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$@"\necho fixture-stderr >&2\nexit "$ENCODER_TEST_EXIT"\n'
    )
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(scripts / name)],
        cwd="/",
        env=dict(os.environ, ENCODER_TEST_EXIT=str(exit_code)),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == exit_code
    logs = list((tmp_path / f"AI_system_v4/artifacts/logs/D{dimension}").glob("*.log"))
    assert len(logs) == 1
    assert logs[0].read_text().splitlines() == [
        "-u",
        "AI_system_v4/train.py",
        "--resume",
        "--reuse-existing",
        "--embedding-dim",
        str(dimension),
        "fixture-stderr",
    ]


def test_reuse_training_scopes_campaign_and_records_failure_without_preparation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sys, "argv", ["train.py", "--embedding-dim", "128", "--reuse-existing"]
    )
    monkeypatch.setattr(pipeline, "artifacts", lambda: tmp_path)
    monkeypatch.setattr(
        pipeline,
        "music_state",
        lambda: {"protocol": "fixture", "header": {"identity": "fixture"}},
    )
    monkeypatch.setattr(pipeline, "ingest_available_books", list)
    monkeypatch.setattr(pipeline, "tiny_fit", lambda state: {"status": "fixture"})
    monkeypatch.setattr(pipeline, "readiness", dict)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def refuse_preparation(*args, **kwargs):
        pytest.fail("Reuse must not start preparation")

    monkeypatch.setattr(pipeline.subprocess, "run", refuse_preparation)
    called = []

    def missing_inputs(state, dimension, **kwargs):
        called.append(dimension)
        raise ValueError("Fixture missing input: refuse training")

    monkeypatch.setattr(training, "train_dimension", missing_inputs)
    root = tmp_path / "campaign" / pipeline.config()["version"]
    root.mkdir(parents=True)
    old = root / "sweep.json"
    old.write_text("existing D64 journal")
    with pytest.raises(SystemExit) as error:
        pipeline.main()
    assert error.value.code == 1 and called == [128]
    report = json.loads((root / "D128/sweep.json").read_text())
    assert report["failures"][0]["dimension"] == 128
    assert old.read_text() == "existing D64 journal"
