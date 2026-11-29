import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "AI_system_v3/src"),
    str(ROOT / "AI_system_v2/src"),
    str(ROOT / "AI_system/src"),
]


@pytest.fixture
def cfg():
    from meikural_v3.common import config

    value = config()
    value.update(
        artifact_root="AI_system_v3/artifacts/test_" + uuid.uuid4().hex,
        device="cpu",
        evaluation_device="cpu",
        smoke=True,
    )
    yield value
    shutil.rmtree(ROOT / value["artifact_root"], ignore_errors=True)


@pytest.fixture
def item():
    import torch

    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(7)
    n = 25
    melody = torch.randn(1, n * 4, 32, generator=generator)
    melody[..., 3] = 0.5
    return {
        "acoustic": torch.randn(1, n, 1024, generator=generator),
        "melody": melody,
        "rhythm": torch.randn(1, n * 4, 128, generator=generator),
        "valid": torch.ones(1, n, dtype=torch.bool),
        "position": (torch.arange(n)[None] + 0.5) / 25,
        "start_s": 0,
        "end_s": 1,
    }
