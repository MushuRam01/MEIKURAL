"""The specified 18.65M-parameter hierarchy; no pretrained or random-label fallback."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, position):
    half = x.shape[-1] // 2
    frequency = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    angle = position[:, None, :, None] * frequency
    a, b = x[..., :half], x[..., half:]
    return torch.cat(
        [a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1
    ).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["d_model"]
        self.heads = c["heads"]
        self.self_attn = nn.MultiheadAttention(d, self.heads, batch_first=True)
        self.linear1 = nn.Linear(d, c["ffn_dim"])
        self.linear2 = nn.Linear(c["ffn_dim"], d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.dropout = nn.Dropout(c["dropout"])

    def forward(self, x, valid, position):
        b, n, d = x.shape
        q, k, v = F.linear(
            self.norm1(x), self.self_attn.in_proj_weight, self.self_attn.in_proj_bias
        ).chunk(3, -1)
        q, k, v = [
            z.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)
            for z in (q, k, v)
        ]
        attention = F.scaled_dot_product_attention(
            rotate(q, position),
            rotate(k, position),
            v,
            attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout.p if self.training else 0,
        )
        x = x + self.dropout(
            self.self_attn.out_proj(attention.transpose(1, 2).reshape(b, n, d))
        )
        x = x + self.dropout(
            self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x)))))
        )
        return x * valid[..., None]


def pool(x, valid, scorer, duration=None):
    if not valid.any():
        raise ValueError("No valid states to pool")
    score = scorer(x).squeeze(-1).float()
    if duration is not None:
        score = score + duration.clamp_min(1e-8).log()
    weight = torch.softmax(score.masked_fill(~valid, -torch.inf), -1).to(x.dtype)
    return (x * weight[..., None]).sum(-2)


def masked_stem(stem, values, valid):
    x = values.transpose(1, 2)
    mask = valid
    for layer in stem:
        x = layer(x)
        if isinstance(layer, nn.Conv1d):
            mask = mask[:, :: layer.stride[0]][:, : x.shape[-1]]
        x = x * mask[:, None]
    return x.transpose(1, 2)


def phrase_groups(
    times, boundary_scores=None, minimum=2.0, maximum=20.0, threshold=0.5
):
    if boundary_scores is None:
        return torch.floor(times / 5).long()
    clock = times.detach().cpu().tolist()
    scores = boundary_scores.detach().cpu().tolist()
    identifiers, group, began = [], 0, clock[0]
    for i, time in enumerate(clock):
        if i and (
            time - began >= maximum
            or time - clock[i - 1] > 0.1
            or (time - began >= minimum and scores[i] >= threshold)
        ):
            group += 1
            began = time
        identifiers.append(group)
    return torch.tensor(identifiers, device=times.device)


class Hierarchy(nn.Module):
    def __init__(self, c, classes):
        super().__init__()
        self.c = c
        d = c["d_model"]
        self.acoustic_projection = nn.Linear(c["acoustic_input_dim"], d)
        self.melody_stem = nn.Sequential(
            nn.Conv1d(32, 128, 5, 2, 2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, 2, 2),
            nn.GELU(),
            nn.Conv1d(128, d, 1),
        )
        self.rhythm_stem = nn.Sequential(
            nn.Conv1d(128, 64, 5, 2, 2),
            nn.GELU(),
            nn.Conv1d(64, 128, 5, 2, 2),
            nn.GELU(),
            nn.Conv1d(128, d, 1),
        )
        self.fusion_gate = nn.Linear(3 * d + 3, 3)
        self.modality_embeddings = nn.Embedding(3, d)
        if c.get("balanced_fusion", False):
            nn.init.normal_(self.modality_embeddings.weight, std=0.02)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)
        self.local_transformer = nn.ModuleList(
            [Block(c) for _ in range(c["local_layers"])]
        )
        self.performance_transformer = nn.ModuleList(
            [Block(c) for _ in range(c["performance_layers"])]
        )
        self.embedding_projection = nn.Sequential(
            nn.Linear(d, c["embedding_dim"]), nn.LayerNorm(c["embedding_dim"])
        )
        self.phrase_and_performance_pool = nn.ModuleList(
            [nn.Linear(d, 1), nn.Linear(d, 1)]
        )
        self.section_head = nn.Sequential(
            nn.Linear(d, 128), nn.GELU(), nn.Linear(128, c["section_classes"])
        )
        self.role_head = nn.Sequential(
            nn.Linear(d, 128), nn.GELU(), nn.Linear(128, c["role_classes"])
        )
        self.boundary_head = nn.Linear(d, 2)
        self.rhythm_head = nn.Linear(d, c["rhythm_outputs"])
        self.quality_head = nn.Linear(d, c["quality_outputs"])
        self.known_class_weights = nn.Linear(c["embedding_dim"], classes, bias=False)
        self.cosine_log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.frontend = None
        if c.get("mert_lora", {}).get("enabled"):
            from meikural_v3.adaptation import MERTLoRA

            self.frontend = MERTLoRA(c["mert_lora"])

    def window(self, item):
        a, m, r, valid = (item[k] for k in ("acoustic", "melody", "rhythm", "valid"))
        if (
            a.ndim != 3
            or a.shape[-1] != 1024
            or m.shape[-1] != 32
            or r.shape[-1] != 128
        ):
            raise ValueError("Invalid feature dimensions")
        if not valid.any() or not all(torch.isfinite(z).all() for z in (a, m, r)):
            raise ValueError("Insufficient/nonfinite input")
        if self.frontend is not None:
            a = self.frontend(item)
        n = a.shape[1]
        audio_mask = valid.repeat_interleave(4, dim=1)
        m = m * audio_mask[:, : m.shape[1], None]
        r = r * audio_mask[:, : r.shape[1], None]
        a = a * valid[..., None]
        streams = [
            self.acoustic_projection(a),
            masked_stem(self.melody_stem, m, audio_mask)[:, :n],
            masked_stem(self.rhythm_stem, r, audio_mask)[:, :n],
        ]
        if self.c.get("balanced_fusion", False):
            streams = [
                F.layer_norm(z.float(), (z.shape[-1],)).to(z.dtype) for z in streams
            ]
        enabled = self.c.get("streams", [True, True, True])
        if len(enabled) != 3 or not any(enabled):
            raise ValueError(
                "At least one of the three musical streams must be enabled"
            )
        streams = [
            z if enabled[i] else torch.zeros_like(z) for i, z in enumerate(streams)
        ]
        reliability = torch.stack(
            [
                valid.float(),
                F.avg_pool1d(m[..., 3].unsqueeze(1), 4, 4, ceil_mode=True)
                .squeeze(1)[:, :n]
                .clamp(0, 1),
                valid.float(),
            ],
            -1,
        )
        reliability = reliability * torch.tensor(enabled, device=a.device)
        weight = self.fusion_gate(torch.cat([*streams, reliability], -1)).float()
        weight = torch.softmax(weight.masked_fill(reliability <= 0, -1e4), -1)
        h = (
            sum(
                (z + self.modality_embeddings.weight[i]) * weight[..., i, None]
                for i, z in enumerate(streams)
            )
            * valid[..., None]
        )
        if self.c.get("balanced_fusion", False):
            h = F.layer_norm(h.float(), (h.shape[-1],)).to(h.dtype) * valid[..., None]
        for block in self.local_transformer:
            if self.training and self.c.get("gradient_checkpointing", False):
                from torch.utils.checkpoint import checkpoint

                h = checkpoint(
                    block, h, valid, item["position"] * 25, use_reentrant=False
                )
            else:
                h = block(h, valid, item["position"] * 25)
        return h

    def forward(self, windows, progress=None):
        if not windows:
            raise ValueError("No usable windows")
        states, positions, weights = [], [], []
        for item in windows:
            item = {
                k: v.to(self.modality_embeddings.weight.device)
                if isinstance(v, torch.Tensor)
                else v
                for k, v in item.items()
            }
            if progress:
                progress("Scoring chronological context")
            h = self.window(item)[0]
            valid = item["valid"][0]
            t = item["position"][0]
            u = (t - item["start_s"]) / max(item["end_s"] - item["start_s"], 1e-6)
            states.append(h[valid].float())
            positions.append(t[valid])
            weights.append((1 - (2 * u[valid] - 1).abs()).clamp_min(1e-3))
        time, inverse = torch.unique(
            torch.floor(torch.cat(positions) * 25 + 1e-4).long(),
            sorted=True,
            return_inverse=True,
        )
        w = torch.cat(weights)
        h = torch.zeros(
            len(time), self.c["d_model"], device=w.device, dtype=states[0].dtype
        ).index_add(0, inverse, torch.cat(states) * w[:, None])
        denominator = torch.zeros(len(time), device=w.device).index_add(0, inverse, w)
        h = h / denominator[:, None]
        t = (time.float() + 0.5) / 25
        boundary_scores = (
            self.boundary_head(h)[:, 0].sigmoid()
            if self.c.get("phrase_mode") == "learned_experimental"
            else None
        )
        phrase_ids = phrase_groups(
            t,
            boundary_scores,
            self.c["phrase_min_seconds"],
            self.c["phrase_max_seconds"],
        )
        phrases, centres, lengths = [], [], []
        for identifier in torch.unique(phrase_ids, sorted=True):
            selected = phrase_ids == identifier
            phrases.append(
                pool(
                    h[selected],
                    torch.ones(int(selected.sum()), dtype=torch.bool, device=h.device),
                    self.phrase_and_performance_pool[0],
                )
            )
            centres.append(t[selected].mean())
            lengths.append(selected.sum().float() / 25)
        p = torch.stack(phrases)
        centre = torch.stack(centres)
        maximum = self.c["max_performance_phrases"]
        stride = self.c["performance_stride_phrases"]
        merged = torch.zeros_like(p)
        counts = torch.zeros(len(p), 1, device=p.device)
        start = 0
        while True:
            end = min(start + maximum, len(p))
            z = p[start:end][None]
            valid = torch.ones(1, end - start, device=p.device, dtype=torch.bool)
            for block in self.performance_transformer:
                z = block(z, valid, centre[start:end][None])
            indices = torch.arange(start, end, device=p.device)
            merged = merged.index_add(0, indices, z[0])
            counts = counts.index_add(
                0, indices, torch.ones(end - start, 1, device=p.device)
            )
            if end == len(p):
                break
            start += stride
        pooled = pool(
            merged / counts,
            torch.ones(len(p), dtype=torch.bool, device=p.device),
            self.phrase_and_performance_pool[1],
            torch.stack(lengths),
        )
        embedding = F.normalize(self.embedding_projection(pooled), dim=-1)
        logits = F.linear(
            embedding, F.normalize(self.known_class_weights.weight, dim=-1)
        ) * self.cosine_log_scale.exp().clamp(max=100)
        return {
            "logits": logits,
            "embedding": embedding,
            "time_s": t,
            "section_logits": self.section_head(h),
            "role_logits": self.role_head(h),
            "boundary_logits": self.boundary_head(h),
            "rhythm": self.rhythm_head(h),
            "quality": self.quality_head(h),
        }
