"""Optional real MERT query/value LoRA; frozen weights stay in their pinned snapshot."""

import json
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from meikural_v3.common import ROOT, file_hash


class ResidualAdapter(nn.Module):
    def __init__(self, width, rank, alpha, dropout):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, values):
        return self.b(self.a(self.dropout(values))) * self.scale


class MERTLoRA(nn.Module):
    def __init__(self, cfg, backbone=None):
        super().__init__()
        if backbone is None:
            from ragsense.encoders.mert import FrozenMERT

            path = ROOT / cfg["encoder_config"]
            if file_hash(path) != cfg["encoder_config_sha256"]:
                raise ValueError("Adaptation base encoder configuration drift")
            encoder_cfg = json.loads(path.read_text())
            encoder_cfg["device"] = "cpu"
            py_state, np_state = random.getstate(), np.random.get_state()
            cuda_initialized, initial_seed = (
                torch.cuda.is_initialized(),
                torch.initial_seed(),
            )
            rng_devices = (
                list(range(torch.cuda.device_count())) if cuda_initialized else []
            )
            directory = ROOT / "AI_system_v3/artifacts"
            directory.mkdir(exist_ok=True)
            try:
                with (
                    torch.random.fork_rng(devices=rng_devices),
                    tempfile.NamedTemporaryFile(
                        mode="w", suffix=".json", dir=directory
                    ) as stream,
                ):
                    json.dump(encoder_cfg, stream)
                    stream.flush()
                    backbone = FrozenMERT(stream.name).model
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
                if not cuda_initialized:
                    torch.cuda.manual_seed_all(initial_seed)
        # Only small adapters are registered/saved; the immutable base is verified on load.
        object.__setattr__(self, "backbone", backbone.eval().requires_grad_(False))
        self.adapters = nn.ModuleDict()
        layers = backbone.layers
        if not 0 < cfg["last_layers"] <= len(layers):
            raise ValueError("Invalid MERT adaptation depth")
        for index in range(len(layers) - cfg["last_layers"], len(layers)):
            for name in ("query_proj", "value_proj"):
                projection = getattr(layers[index].attn, name)
                key = f"layer_{index}_{name}"
                adapter = ResidualAdapter(
                    projection.in_features, cfg["rank"], cfg["alpha"], cfg["dropout"]
                )
                self.adapters[key] = adapter
                projection.register_forward_hook(
                    lambda module, inputs, output, adapter=adapter: (
                        output + adapter(inputs[0])
                    )
                )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.backbone._apply(fn)
        return self

    def forward(self, item):
        waveform = item.get("waveform")
        if waveform is None:
            raise ValueError(
                "Encoder adaptation requires raw waveform windows; frozen token caches are not adapted evidence"
            )
        rotary = getattr(self.backbone, "embed_positions", None)
        if rotary is not None:
            # Pinned MERT caches rotary angles without a dtype key; initialise in FP32 in every mode.
            with torch.autocast(device_type=waveform.device.type, enabled=False):
                rotary._cos = None
                rotary(
                    torch.empty(
                        1,
                        item["acoustic"].shape[1],
                        1024,
                        device=waveform.device,
                        dtype=torch.float32,
                    )
                )
        out = self.backbone(input_values=waveform, output_hidden_states=False)
        states = out.last_hidden_state
        maximum = item["acoustic"].shape[1]
        if states.shape[1] > maximum or states.shape[2] != 1024:
            raise ValueError(
                "Adapted encoder clock/shape differs from admitted features"
            )
        valid = (
            F.pad(out.feature_attention_mask, (0, maximum - states.shape[1]))
            & item["valid"]
        )
        return F.pad(states, (0, 0, 0, maximum - states.shape[1])) * valid[..., None]
