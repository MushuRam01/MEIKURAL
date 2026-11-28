"""Small task-trained neural classifier; numeric, checksummed portable releases."""

import json
from pathlib import Path

import numpy as np
import torch
from meikural_v2.common import file_hash
from torch import nn


class Network(nn.Module):
    def __init__(self, dimensions, classes, hidden=256, dropout=0.4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dimensions, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, classes),
        )

    def forward(self, x):
        return self.layers(x)


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


class Model:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / "model.json").read_text())
        if file_hash(folder / "weights.npz") != self.meta["weights_sha256"]:
            raise ValueError("Model checksum mismatch")
        for relative, expected in (
            self.meta.get("source_hashes", {})
            if self.meta.get("package_versions")
            else {}
        ).items():
            if file_hash(folder / "source_snapshot" / relative) != expected:
                raise ValueError("Fitted source snapshot corruption")
        with np.load(folder / "weights.npz", allow_pickle=False) as f:
            self.arrays = {k: f[k] for k in f.files}
        self.labels = self.meta["labels"]
        self.names = self.meta["names"]
        self.network = None
        if self.meta["kind"] != "pitch_ridge":
            self.network = Network(
                len(self.arrays["mean"]), len(self.labels), self.meta["hidden"], 0
            ).eval()
            self.network.load_state_dict(
                {
                    k: torch.from_numpy(v.copy())
                    for k, v in self.arrays.items()
                    if k not in ["mean", "scale"]
                }
            )

    def transform(self, X):
        x = np.asarray(X, dtype=np.float32)
        if x.shape[-1] != len(self.arrays["mean"]) or not np.isfinite(x).all():
            raise ValueError("Feature shape/value mismatch")
        return np.clip((x - self.arrays["mean"]) / self.arrays["scale"], -8, 8)

    def logits(self, X):
        z = self.transform(X)
        if self.network is None:
            return z @ self.arrays["weight"] + self.arrays["bias"]
        with torch.inference_mode():
            return self.network(torch.from_numpy(z)).numpy()

    def scores(self, X):
        return softmax(self.logits(X) / self.meta.get("temperature", 1.0))
