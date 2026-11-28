"""Portable frozen linear head: same float32 transform in fitting and inference."""

import json
from pathlib import Path

import numpy as np
from ragsense.common import file_hash


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    values = np.exp(values - values.max(axis=-1, keepdims=True))
    return (values / values.sum(axis=-1, keepdims=True)).astype(np.float32)


class Head:
    def __init__(self, path):
        path = Path(path)
        self.manifest = json.loads((path / "model.json").read_text())
        if file_hash(path / "model.npz") != self.manifest["npz_sha256"]:
            raise ValueError("Model payload checksum mismatch")
        with np.load(path / "model.npz", allow_pickle=False) as data:
            self.arrays = {k: data[k] for k in data.files}
        self.labels = self.manifest["labels"]
        self.names = self.manifest["names"]
        if self.arrays["weight"].shape != (len(self.labels), len(self.arrays["mean"])):
            raise ValueError("Model dimension mismatch")
        if any(not np.isfinite(v).all() for v in self.arrays.values()):
            raise ValueError("Nonfinite model")

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.shape[-1] != len(self.arrays["mean"]) or not np.isfinite(X).all():
            raise ValueError("Invalid feature matrix")
        return np.clip(
            (X - self.arrays["mean"]) / self.arrays["scale"],
            -self.manifest["feature_clip"],
            self.manifest["feature_clip"],
        )

    def logits(self, X):
        return self.transform(X) @ self.arrays["weight"].T + self.arrays["bias"]

    def scores(self, X, temperature=1.0):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid temperature")
        return softmax(self.logits(X) / temperature)

    def nearest_centroid_similarity(self, X):
        X = np.atleast_2d(X)
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        return ((X / np.maximum(norm, 1e-12)) @ self.arrays["centroids"].T).max(axis=1)

    def ranking(self, score, n=7):
        return [
            {
                "concept_id": self.labels[i],
                "name": self.names[self.labels[i]],
                "score": float(score[i]),
            }
            for i in np.argsort(-np.asarray(score), kind="stable")[:n]
        ]
