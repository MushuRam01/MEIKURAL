import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn


def inspector():
    path = Path(__file__).resolve().parents[1] / "scripts/investigate_pilot.py"
    spec = importlib.util.spec_from_file_location("pilot_inspector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diagnostic_distinguishes_identical_and_distinct_vectors():
    module = inspector()
    identical = module.vector_stats([[1.0, 0.0], [1.0, 0.0]])
    distinct = module.vector_stats([[1.0, 0.0], [0.0, 1.0]])
    assert identical["pair_cosine_mean"] == 1 and identical["mean_dimension_std"] == 0
    assert distinct["pair_cosine_mean"] == 0 and distinct["mean_dimension_std"] > 0
    with pytest.raises(ValueError, match="Finite"):
        module.vector_stats([[np.nan]])
    with pytest.raises(ValueError, match="class-map"):
        module.report_predictions({"rows": [{"logits": [1.0]}]}, ["a", "b"], {})


def test_optional_overfit_check_never_reads_selection_examples(monkeypatch):
    module = inspector()

    class Tiny(nn.Module):
        def __init__(self, settings, classes):
            super().__init__()
            self.linear = nn.Linear(2, classes)

        def forward(self, windows):
            return {"logits": self.linear(windows[0]["x"])}

    monkeypatch.setattr(module, "Hierarchy", Tiny)
    calls = []

    class Reader:
        def receipt_path(self, checksum):
            return checksum

        def load(self, checksum, device, limit):
            assert not checksum.startswith("selection")
            calls.append(checksum)
            return (
                [
                    {
                        "x": torch.tensor(
                            [1.0, 0.0] if checksum.startswith("a") else [0.0, 1.0],
                            device=device,
                        )
                    }
                ],
                {},
            )

    roster = {
        "fit": {
            f"{label}{i}": [
                {"file_checksum": f"{label}{i}", "label_id": label, "role": "fit"}
            ]
            for label in ("a", "b")
            for i in range(2)
        },
        "selection": {
            "selection": [
                {"file_checksum": "selection", "label_id": "a", "role": "selection"}
            ]
        },
    }
    result = module.overfit_check({"perception": {}}, Reader(), roster, 2026, 2, "cpu")
    assert len(calls) == 4 and len(set(calls)) == 4
    assert result["weights_saved_or_activated"] is False
