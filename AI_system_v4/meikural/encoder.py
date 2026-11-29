"""The fixed V4 three-block CNN; D is its sole architecture ablation."""

import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self, dimension, classes, dropout=0.25):
        super().__init__()
        if dimension not in (64, 128, 256, 512, 1024) or classes < 1:
            raise ValueError("Unsupported dimension/class count")
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(a, b, kernel, padding=(kernel[0] // 2, kernel[1] // 2)),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                    nn.MaxPool2d((2, 4)),
                )
                for a, b, kernel in [
                    (1, 16, (3, 7)),
                    (16, 32, (5, 5)),
                    (32, 64, (3, 3)),
                ]
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(768, dimension)
        self.classifier = nn.Linear(dimension, classes)

    def forward(self, x, mask):
        if (
            x.ndim != 4
            or x.shape[1:3] != (1, 240)
            or mask.shape != (x.shape[0], x.shape[-1])
            or not mask.any(1).all()
        ):
            raise ValueError("Invalid spectrogram/frame mask")
        mask = mask.bool()
        x = x * mask[:, None, None, :]
        for block in self.blocks:
            # Mask before temporal max pooling; ReLU makes invalid zero positions neutral.
            for layer in block[:-1]:
                x = layer(x)
            x = x * mask[:, None, None, :]
            x = block[-1](x)
            mask = F.max_pool1d(mask.float()[:, None, :], 4, 4).squeeze(1).bool()
        x = (x * mask[:, None, None, :]).sum(-1, keepdim=True) / mask.sum(-1)[
            :, None, None, None
        ].clamp_min(1)
        x = F.adaptive_avg_pool2d(x, (12, 1)).flatten(1)
        vector = F.normalize(self.projection(self.dropout(x)), dim=-1, eps=1e-8)
        return vector, self.classifier(vector)


def pool(vectors, weights):
    weights = torch.as_tensor(weights, dtype=vectors.dtype, device=vectors.device)
    if (
        weights.ndim != 1
        or len(weights) != len(vectors)
        or not torch.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid duration weights")
    return F.normalize(
        (vectors * (weights / weights.sum())[:, None]).sum(0), dim=0, eps=1e-8
    )
