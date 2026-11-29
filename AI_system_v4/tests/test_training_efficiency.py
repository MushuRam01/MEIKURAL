"""Bounded cache integrity and chunk batching checks; no corpus fitting."""

import numpy as np
import pytest
import torch
from meikural.common import file_hash
from meikural.encoder import Encoder
from meikural.training import FeatureStore, encode_chunks


def test_verified_cache_is_bounded_and_rejects_bad_payloads(tmp_path):
    path = tmp_path / "chunk.npz"
    np.savez_compressed(
        path, stft=np.ones((240, 1292), np.float16), valid_frames=np.ones(1292, bool)
    )
    chunk = {"feature_path": path, "feature_sha256": file_hash(path)}
    store = FeatureStore(0.001)
    first = store.get(chunk)
    assert store.get(chunk) is first
    assert not first["stft"].flags.writeable
    assert store.bytes == 240 * 1292 * 2 + 1292
    uncached = FeatureStore(0)
    uncached.get(chunk)
    assert not uncached.data and uncached.bytes == 0
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        uncached.get(chunk)
    np.savez_compressed(
        path, stft=np.ones((240, 1292), np.float16), valid_frames=np.zeros(1292, bool)
    )
    with pytest.raises(ValueError, match="Invalid CNN payload"):
        store.get(dict(chunk, feature_sha256=file_hash(path)))


def test_batched_encoding_preserves_order_tail_and_eval_values(tmp_path, monkeypatch):
    from meikural import training

    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = Encoder(64, 2, 0).eval()
    chunks = []
    for i in range(5):
        path = tmp_path / f"{i}.npz"
        np.savez_compressed(
            path,
            stft=np.random.default_rng(i).random((240, 1292)).astype(np.float16),
            valid_frames=np.arange(1292) < (216 + i * 150),
        )
        chunks.append({"feature_path": path, "feature_sha256": file_hash(path)})
    settings = {"encoder": {"microbatch_chunks": 1}}
    monkeypatch.setattr(training, "config", lambda: settings)
    store = FeatureStore(0.01)
    with torch.inference_mode():
        serial = encode_chunks(model, chunks, "cpu", store=store)
        settings["encoder"]["microbatch_chunks"] = 4
        batched = encode_chunks(model, chunks, "cpu", store=store)
    assert batched.shape == (5, 64)
    torch.testing.assert_close(batched, serial, atol=2e-6, rtol=2e-5)
    model.train()
    z = encode_chunks(model, chunks[:2], "cpu", store=store)
    z[:, 0].sum().backward()
    assert torch.isfinite(model.projection.weight.grad).all()
