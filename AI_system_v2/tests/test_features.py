import numpy as np
import pytest
from meikural_v2.common import config
from meikural_v2.engine import duration_weights
from meikural_v2.features import normalize, tonic_consensus, vector


def test_gain_and_silence():
    c = config()["features"]
    x = np.full(100, 0.001, np.float32)
    y, gain = normalize(x, c)
    assert gain == 10 and np.allclose(y, 0.01)
    y, gain = normalize(np.array([2.0, -2.0], np.float32), c)
    assert np.max(np.abs(y)) <= 0.99
    assert normalize(np.zeros(100), c)[1] == 0


def test_octave_and_transposition_invariance():
    c = config()["features"]
    step = c["pitch_step_frames"] * c["hop_size"] / c["sample_rate"]
    t = np.arange(640) * step
    p = 110 * 2 ** (np.tile([0, 2, 3, 5, 7, 8, 10, 12], 80) / 12)
    a = vector(p, t, 110, c)
    assert a.shape == (724,) and np.isfinite(a).all()
    assert np.allclose(a, vector(p * 2, t, 220, c), atol=1e-6)
    assert np.allclose(
        a, vector(p * 2 ** (3 / 12), t, 110 * 2 ** (3 / 12), c), atol=1e-6
    )
    assert np.allclose(a, vector(p, t, 220, c), atol=1e-6)
    hz, agreement = tonic_consensus([110, 220, 440])
    assert abs(hz - 110) < 1e-6 and agreement == 1
    assert tonic_consensus([]) == (None, 0)
    with pytest.raises(ValueError):
        vector(np.zeros(100), np.arange(100) * step, 110, c)


def test_overlap_weights_do_not_count_audio_twice():
    assert np.allclose(duration_weights([0, 15, 30], [30, 45, 60]), [22.5, 15, 22.5])
    assert np.allclose(duration_weights([0], [1]), [1])


def test_short_silent_audio_has_no_guessed_tonic_and_cache_corruption_is_refused(
    tmp_path,
):
    import soundfile as sf
    from meikural_v2.features import extract

    cfg = config()
    cfg["artifact_root"] = str(tmp_path)
    source = tmp_path / "silence.wav"
    sf.write(source, np.zeros(441), 44100)
    data, meta = extract(source, cfg)
    assert (
        data["X"].shape == (0, 724)
        and meta["tonic_hz"] is None
        and meta["window_failures"]
    )
    cached, again = extract(source, cfg)
    assert (
        np.array_equal(data["X"], cached["X"]) and again["protocol"] == meta["protocol"]
    )
    payload = next((tmp_path / "features").rglob("*.npz"))
    with payload.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="corruption"):
        extract(source, cfg)


def test_single_window_plot_has_visible_predictions(monkeypatch):
    import matplotlib.axes
    from meikural_v2.visuals import figure

    seen = []
    original = matplotlib.axes.Axes.plot

    def plot(self, *args, **kwargs):
        seen.append(kwargs.get("marker"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", plot)
    image = figure(
        {
            "ranking": [{"label_id": "a", "raag": "A"}],
            "windows": [{"start_s": 0, "end_s": 12, "scores": [0.8, 0.2]}],
            "labels": ["a", "b"],
            "duration_s": 12,
            "pitch_occupancy": [1 / 60] * 60,
            "explanation": "Fixture",
        }
    )
    assert image.read(8) == b"\x89PNG\r\n\x1a\n" and seen == ["o"]
