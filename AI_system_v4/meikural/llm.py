"""One pinned local NF4 Qwen3-VL instance; V4-specific runtime, offline inference."""

import gc
import json

from meikural.common import artifacts, config, file_hash, save_json

_RESIDENT_MODEL = None


def resident_model_owns_gpu():
    return _RESIDENT_MODEL is not None and _RESIDENT_MODEL.model is not None


def json_object_end(text):
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    quoted = False
    escaped = False
    for index, char in enumerate(text[start:], start):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def prepare_model():
    from huggingface_hub import snapshot_download

    cfg = config()["llm"]
    folder = artifacts() / "llm_weights"
    snapshot_download(
        cfg["model_id"],
        revision=cfg["revision"],
        local_dir=folder,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.jinja",
            "LICENSE",
            "README.md",
        ],
    )
    manifest = {
        "model_id": cfg["model_id"],
        "revision": cfg["revision"],
        "files": {
            p.name: file_hash(p)
            for p in sorted(folder.iterdir())
            if p.is_file() and p.name != "verified.json"
        },
    }
    old = folder / "verified.json"
    if old.exists() and json.loads(old.read_text()) != manifest:
        raise ValueError("Local pinned model changed")
    save_json(old, manifest)
    return manifest


def verify_model():
    cfg = config()["llm"]
    folder = artifacts() / "llm_weights"
    manifest = json.loads((folder / "verified.json").read_text())
    if (
        manifest["model_id"] != cfg["model_id"]
        or manifest["revision"] != cfg["revision"]
    ):
        raise ValueError("Unexpected VLM revision")
    for name, sha in manifest["files"].items():
        if (
            __import__("pathlib").Path(name).name != name
            or file_hash(folder / name) != sha
        ):
            raise ValueError("Local VLM checksum mismatch")
    return manifest


class LocalModel:
    def __init__(self):
        self.model = None
        self.processor = None
        self.gpu_file = None

    def load(self):
        global _RESIDENT_MODEL
        if self.model is not None:
            return
        import fcntl

        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )

        verify_model()
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Local four-bit VLM requires CUDA; acoustic/book tools remain usable"
            )
        self.gpu_file = (artifacts() / ".gpu.lock").open("a")
        try:
            fcntl.flock(self.gpu_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            folder = artifacts() / "llm_weights"
            self.processor = AutoProcessor.from_pretrained(
                folder, local_files_only=True
            )
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                folder,
                local_files_only=True,
                dtype=torch.bfloat16,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                ),
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval()
            _RESIDENT_MODEL = self
        except BaseException:
            self.unload()
            raise

    def unload(self):
        global _RESIDENT_MODEL
        import torch

        if _RESIDENT_MODEL is self:
            _RESIDENT_MODEL = None
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if self.gpu_file:
            self.gpu_file.close()
            self.gpu_file = None

    def reply(self, system, context, images=None):
        import torch
        from PIL import Image

        self.load()
        cfg = config()["llm"]
        current = dict(context)
        history = current.pop("history", [])
        parts = []
        for path in (images or [])[: cfg["max_images"]]:
            image = Image.open(path).convert("RGB")
            image.thumbnail((640, 640))
            parts.append({"type": "image", "image": image})
        image_parts = list(parts)

        def excerpt(value, limit):
            if isinstance(value, str):
                return value[:limit]
            if isinstance(value, list):
                if (
                    len(value) > 3
                    and isinstance(value[0], dict)
                    and ("interval_seconds" in value[0] or "start_seconds" in value[0])
                ):
                    return [
                        excerpt(value[round(i * (len(value) - 1) / 2)], limit)
                        for i in range(3)
                    ]
                return [excerpt(v, limit) for v in value[:3]]
            if isinstance(value, dict):
                return {k: excerpt(v, limit) for k, v in value.items()}
            return value

        for attempt in range(6):
            parts = image_parts + [
                {
                    "type": "text",
                    "text": json.dumps(current, ensure_ascii=False, allow_nan=False),
                }
            ]
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]}
            ]
            messages.extend(
                {
                    "role": item["role"],
                    "content": [{"type": "text", "text": item["content"]}],
                }
                for item in history[-4:]
            )
            messages.append({"role": "user", "content": parts})
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            length = inputs["input_ids"].shape[-1]
            if length <= cfg["context_tokens"] - cfg["max_new_tokens"]:
                break
            current = excerpt(current, max(150, 800 // (attempt + 1)))
            current["prompt_excerpts_shortened"] = True
            trimmed = []
            for item in history[-4:]:
                try:
                    content = json.dumps(
                        excerpt(
                            json.loads(item["content"]), max(150, 800 // (attempt + 1))
                        ),
                        ensure_ascii=False,
                    )
                except ValueError:
                    content = item["content"][:800]
                trimmed.append(dict(item, content=content))
            history = trimmed
        maximum = min(cfg["max_new_tokens"], cfg["context_tokens"] - length)
        if maximum < 64:
            raise ValueError("VLM schema/evidence cannot fit the configured context")
        inputs = inputs.to(self.model.device)
        from transformers import StoppingCriteria, StoppingCriteriaList

        processor = self.processor

        class OneAction(StoppingCriteria):
            def __call__(self, ids, scores, **kwargs):
                return (
                    json_object_end(
                        processor.decode(ids[0, length:], skip_special_tokens=True)
                    )
                    is not None
                )

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=maximum,
                do_sample=False,
                max_time=float(context.get("remaining_wall_seconds", 300)),
                use_cache=True,
                stopping_criteria=StoppingCriteriaList([OneAction()]),
            )
        answer = self.processor.batch_decode(
            output[:, length:], skip_special_tokens=True
        )[0]
        self.last_usage = {
            "prompt_tokens": int(length),
            "generated_tokens": int(output.shape[-1] - length),
            "image_count": len(images or []),
            "pixel_tensor_shape": list(inputs["pixel_values"].shape)
            if "pixel_values" in inputs
            else None,
        }
        end = json_object_end(answer)
        return answer[:end] if end is not None else answer
