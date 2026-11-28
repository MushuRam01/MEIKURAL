import copy
import json

import numpy as np
import pytest
import torch
from meikural_v3.common import ROOT
from meikural_v3.features import melody_grid, rhythm_features, tonic_candidates
from meikural_v3.model import Hierarchy
from meikural_v3.training import calibration_record, metrics, supervised_contrastive
from meikural_v3.world import fit_logistic, mutual_groups


def test_model_count_and_gradient(cfg, item):
    model = Hierarchy(cfg["perception"], 61)
    expected = json.loads(
        (ROOT / "AI_system_v3/references/parameter_budget.json").read_text()
    )
    assert (
        sum(p.numel() for p in model.parameters())
        == expected["custom_parameters_per_member"]
    )
    result = model([item])
    assert result["logits"].shape == (61,)
    assert result["role_logits"].shape == (25, 10)
    result["logits"].sum().backward()
    assert model.local_transformer[0].self_attn.in_proj_weight.grad.norm() > 0


def test_overlap_does_not_double_time(cfg, item):
    model = Hierarchy(cfg["perception"], 2).eval()
    with torch.no_grad():
        a, b = model([item]), model([item, copy.deepcopy(item)])
    assert len(a["time_s"]) == len(b["time_s"]) == 25
    torch.testing.assert_close(a["logits"], b["logits"], atol=1e-5, rtol=1e-5)
    assert torch.diff(a["time_s"]).min() > 0


def test_invalid_input_refused(cfg, item):
    item["valid"].zero_()
    with pytest.raises(ValueError, match="Insufficient"):
        Hierarchy(cfg["perception"], 2)([item])


def test_pitch_transposition_and_gaps():
    times = np.arange(10) * 0.04
    pitch = np.full(10, 220.0)
    target = np.arange(0.02, 0.34, 0.01)
    a = melody_grid(
        times, pitch, np.ones(10), target, [{"hz": 110, "support": 1}], 0.06
    )
    b = melody_grid(
        times, pitch * 2, np.ones(10), target, [{"hz": 220, "support": 1}], 0.06
    )
    np.testing.assert_allclose(a[:, 8:], b[:, 8:], atol=1e-5)
    assert melody_grid(times, pitch, np.ones(10), target, [], 0.02)[:, 3].sum() == 0
    pitch[4:6] = 0
    missing = melody_grid(times, pitch, np.ones(10), np.array([0.18, 0.2]), [], 0.06)
    assert not missing[:, 3].any()


def test_tonic_octaves_share_candidate():
    rows = tonic_candidates([{"hz": 110}, {"hz": 220}, {"hz": 123.47}])
    assert len(rows) == 2
    assert rows[0]["support"] == pytest.approx(2 / 3)
    assert tonic_candidates([]) == []


def test_rhythm_grid_shape_and_finiteness():
    audio = np.sin(2 * np.pi * 220 * np.arange(24000) / 24000).astype(np.float32)
    values = rhythm_features(audio)
    assert values.shape == (100, 128)
    assert np.isfinite(values).all()


def test_unknowns_not_in_known_denominator():
    rows = [{"truth": "a", "logits": [2, 0]}, {"truth": "novel", "logits": [0, 2]}]
    report = metrics(rows, ["a", "b"])
    assert report["accuracy"] == 1
    assert report["known_groups"] == report["unknown_groups"] == 1


def test_tiny_calibration_is_uninformative():
    result = calibration_record(np.array([[1, 0]]), ["a"], ["a", "b"])
    assert result["conformal_quantile"] == 1
    assert not result["acceptance_enabled"]


def test_contrastive_without_valid_positives():
    x = torch.randn(3, 4, requires_grad=True)
    loss = supervised_contrastive(x, torch.arange(3))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_novelty_fit_and_discovery():
    generator = np.random.default_rng(3)
    arrays = np.concatenate(
        [generator.normal(0, 0.1, (10, 4)), generator.normal(2, 0.1, (10, 4))]
    )
    result = fit_logistic(arrays, [0] * 10 + [1] * 10)
    assert np.isfinite(result["weight"]).all()
    assert result["weight"].sum() > 0
    groups = mutual_groups([[1, 0], [0.99, 0.01], [-1, 0]], 0.9)
    assert sorted(map(len, groups)) == [1, 2]
    with pytest.raises(ValueError):
        fit_logistic(arrays, [1] * 20)
