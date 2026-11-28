import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AI_system/src"))
from ragsense.models.data import parent_weights, validation_roles
from ragsense.models.head import Head
from ragsense.models.train import metrics, train
from ragsense.runtime import config, output


def test_roles_are_group_disjoint_and_training_weights_balance_parents():
    records = {
        str(i): {
            "primary_split": "validation",
            "primary_evaluation_scope": "known",
            "final_label": {"concept_id": str(i % 2)},
            "leakage_group": str(i),
        }
        for i in range(8)
    }
    roles = validation_roles(records, "primary", 0.5, 42)
    assert set(roles.values()) == {"selection", "calibration"}
    assert roles == validation_roles(records, "primary", 0.5, 42)
    rows = [
        {
            "inventory_id": "a",
            "evidence_group": "g",
            "label_id": "c",
            "valid_duration_s": 15,
        },
        {
            "inventory_id": "a",
            "evidence_group": "g",
            "label_id": "c",
            "valid_duration_s": 15,
        },
        {
            "inventory_id": "b",
            "evidence_group": "h",
            "label_id": "c",
            "valid_duration_s": 30,
        },
    ]
    w = parent_weights(rows)
    assert w[0] + w[1] == pytest.approx(w[2])


def test_training_and_portable_reload(tmp_path, monkeypatch):
    cfg = config()
    cfg["output_root"] = str(tmp_path)
    cfg["device"] = "cpu"
    cfg["training"]["epochs"] = 4
    cfg["training"]["learning_rate"] = 0.03
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 4)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    rows = [
        {
            "inventory_id": str(i),
            "evidence_group": str(i),
            "label_id": str(y[i]),
            "valid_duration_s": 1,
            "role": "train" if i < 24 else "selection" if i < 32 else "calibration",
        }
        for i in range(40)
    ]
    meta = {
        "labels": ["0", "1"],
        "names": {"0": "A", "1": "B"},
        "identity": "fixture",
        "feature_protocol": "fixture",
        "group_roles": {str(i): r["role"] for i, r in enumerate(rows)},
    }
    output(cfg, "primary").mkdir(parents=True)
    monkeypatch.setattr("ragsense.models.train.prepare", lambda *args: (X, rows, meta))
    train(cfg, "primary")
    model = Head(output(cfg, "primary"))
    assert model.scores(X).shape == (40, 2)
    assert np.allclose(model.scores(X).sum(1), 1)
    result = metrics(model.scores(X), rows, "selection", model.labels)
    assert result["groups"] == 8 and np.isfinite(result["macro_f1"])
    (output(cfg, "primary") / "model.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        Head(output(cfg, "primary"))
