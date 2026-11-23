"""Initial frozen MERT2 adapter; no classifier, melody branch, or corpus extraction."""

import hashlib
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModel

ROOT = Path(__file__).resolve().parents[4]


def select_device(requested):
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; choose cpu or repair the CUDA environment"
        )
    return (
        "cuda"
        if requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
        else "cpu"
    )


def prepare_waveform(audio, sample_rate, cfg):
    from math import gcd

    from scipy.signal import resample_poly

    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or x.size == 0 or sample_rate <= 0 or not np.isfinite(x).all():
        raise ValueError(
            "Expected finite, nonempty mono or samples-by-channels audio and a positive sample rate"
        )
    if len(x) > round(cfg["maximum_seconds"] * sample_rate):
        raise ValueError(
            "Adapter accepts at most one configured window; segment full recordings upstream"
        )
    if sample_rate != cfg["sample_rate"]:
        divisor = gcd(sample_rate, cfg["sample_rate"])
        x = resample_poly(
            x, cfg["sample_rate"] // divisor, sample_rate // divisor
        ).astype(np.float32)
    if len(x) < cfg["minimum_samples"]:
        raise ValueError("insufficient_audio: waveform shorter than encoder minimum")
    if np.sqrt(np.mean(x.astype(np.float64) ** 2)) < cfg["silence_rms"]:
        raise ValueError("insufficient_audio: near-silent waveform")
    gain = min(1.0, cfg["peak_ceiling"] / float(np.abs(x).max()))
    return x * gain, gain


def pool_features(states, mask, layers, frame_rate, step_seconds):
    valid = mask[0].bool()
    selected = [states[i - 1][0, valid].float() for i in layers]
    if not selected or not valid.any():
        raise ValueError("No valid encoder frames")
    summary = torch.cat(
        [v for s in selected for v in (s.mean(0), s.std(0, correction=0))]
    )
    norm = summary.norm()
    if not torch.isfinite(summary).all() or norm <= 0:
        raise ValueError("Nonfinite or zero encoder summary")
    sequence = torch.cat(selected, dim=-1)
    frames_per_step = round(frame_rate * step_seconds)
    if frames_per_step <= 0:
        raise ValueError("Trajectory step must contain at least one frame")
    trajectory = torch.stack([s.mean(0) for s in sequence.split(frames_per_step)])
    counts = [len(s) for s in sequence.split(frames_per_step)]
    return {
        "summary": (summary / norm).cpu().numpy(),
        "trajectory": trajectory.cpu().numpy(),
        "trajectory_valid_duration_s": np.asarray(counts, dtype=np.float32)
        / frame_rate,
        "tokens": torch.stack(selected).cpu().numpy(),
    }


class FrozenMERT:
    def __init__(self, config_path=ROOT / "AI_system/configs/encoder.json"):
        self.cfg = json.loads(Path(config_path).read_text())
        c = self.cfg
        self.device = select_device(c["device"])
        random.seed(c["seed"])
        np.random.seed(c["seed"])
        torch.manual_seed(c["seed"])
        self.config_hash = hashlib.sha256(
            json.dumps(c, sort_keys=True).encode()
        ).hexdigest()
        directory = ROOT / c["local_model_dir"]
        if not directory.is_dir():
            raise FileNotFoundError(f"Pinned model snapshot missing: {directory}")
        marker = json.loads((directory / "snapshot_provenance.json").read_text())
        if marker["model_id"] != c["model_id"] or marker["revision"] != c["revision"]:
            raise ValueError(
                "Model snapshot provenance does not match configured identity/revision"
            )
        manifest = json.loads((directory / "weights_manifest.json").read_text())
        weight = directory / manifest["filename"]
        with weight.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("Checkpoint checksum mismatch")
        for name, expected in marker["source_sha256"].items():
            with (directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Pinned model source mismatch: {name}")
        self.processor = AutoFeatureExtractor.from_pretrained(
            directory, local_files_only=True, trust_remote_code=True
        )
        self.model = (
            AutoModel.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=True,
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
            .to(self.device)
        )
        actual = (
            self.model.config.hidden_size,
            self.model.config.num_hidden_layers,
            self.model.config.frame_rate,
            self.processor.sampling_rate,
        )
        expected = (
            c["expected_hidden_size"],
            c["expected_num_layers"],
            c["expected_frame_rate"],
            c["sample_rate"],
        )
        if actual != expected:
            raise ValueError(f"Encoder configuration mismatch: {actual} != {expected}")
        if not all(1 <= i <= actual[1] for i in c["selected_layers_one_based"]):
            raise ValueError("Selected layer is outside the encoder")
        if self.processor.do_normalize:
            raise ValueError("This checkpoint must not standardize waveform amplitude")

    def encode(self, audio, sample_rate):
        x, gain = prepare_waveform(audio, sample_rate, self.cfg)
        inputs = self.processor(
            x, sampling_rate=self.cfg["sample_rate"], return_tensors="pt"
        ).to(self.device)
        mixed = self.device == "cuda"
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[
            self.cfg["cuda_autocast_dtype"]
        ]
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=dtype) if mixed else nullcontext(),
        ):
            output = self.model(**inputs, output_hidden_states=True)
        if len(output.hidden_states) != self.cfg["expected_num_layers"]:
            raise ValueError("Unexpected hidden-state count")
        result = pool_features(
            output.hidden_states,
            output.feature_attention_mask,
            self.cfg["selected_layers_one_based"],
            self.cfg["expected_frame_rate"],
            self.cfg["trajectory_step_seconds"],
        )
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("Nonfinite encoder features")
        result.update(
            gain=gain,
            input_samples=len(x),
            config_hash=self.config_hash,
            valid_duration_s=len(x) / self.cfg["sample_rate"],
        )
        return result
