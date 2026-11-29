"""Pinned four-bit local Qwen service; tools execute only in the evidence client."""

import json
import re
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request

from meikural_v3.common import ROOT, file_hash, freeze_json

MODEL_DIR = ROOT / "AI_system_v3/artifacts/llm_weights/qwen3_4b"


def prepare_llm(cfg):
    from huggingface_hub import snapshot_download

    snapshot_download(
        cfg["llm"]["model_id"],
        revision=cfg["llm"]["revision"],
        local_dir=MODEL_DIR,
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
        "model": cfg["llm"]["model_id"],
        "revision": cfg["llm"]["revision"],
        "files": {
            p.name: file_hash(p)
            for p in sorted(MODEL_DIR.iterdir())
            if p.is_file() and p.name not in ("verified.json", "verified.json.lock")
        },
    }
    if not any(name.endswith(".safetensors") for name in manifest["files"]):
        raise ValueError("Missing local model weights")
    return freeze_json(MODEL_DIR / "verified.json", manifest)


def verify_model(cfg):
    manifest = json.loads((MODEL_DIR / "verified.json").read_text())
    if (
        manifest["model"] != cfg["llm"]["model_id"]
        or manifest["revision"] != cfg["llm"]["revision"]
    ):
        raise ValueError("Local LLM identity differs from the pinned profile")
    for name, checksum in manifest["files"].items():
        if Path(name).name != name or file_hash(MODEL_DIR / name) != checksum:
            raise ValueError("Local LLM snapshot checksum mismatch")
    return manifest


def parse_reply(text, names):
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    if not matches:
        try:
            value = json.loads(text.strip().removesuffix("</tool_call>").strip())
            if isinstance(value, dict) and set(value) == {"name", "arguments"}:
                matches = [json.dumps(value)]
        except ValueError:
            pass
    if not matches:
        return {"role": "assistant", "content": text.strip()}
    calls = []
    for i, block in enumerate(matches):
        value = json.loads(block)
        if value.get("name") not in names or not isinstance(
            value.get("arguments"), dict
        ):
            raise ValueError("Invalid or unadvertised model tool call")
        calls.append(
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": value["name"],
                    "arguments": json.dumps(value["arguments"]),
                },
            }
        )
    return {"role": "assistant", "content": None, "tool_calls": calls}


def create_llm_app(cfg, generator=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024
    lock = threading.Lock()
    if generator is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        verify_model(cfg)
        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()

        def generator(body):
            tools = body.get("tools", [])
            inputs = tokenizer.apply_chat_template(
                body["messages"],
                tools=tools or None,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            ).to(model.device)
            maximum = min(int(body.get("max_tokens", 768)), 1536)
            maximum = min(maximum, cfg["llm"]["context_tokens"] - inputs.shape[-1])
            if maximum < 64:
                raise ValueError(
                    "LLM context budget exceeded; use smaller evidence packets"
                )
            with torch.inference_mode():
                result = model.generate(
                    inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_new_tokens=maximum,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            answer = result[0, inputs.shape[-1] :]
            text = tokenizer.decode(answer, skip_special_tokens=True)
            return {
                "choices": [
                    {
                        "message": parse_reply(
                            text, {t["function"]["name"] for t in tools}
                        )
                    }
                ],
                "usage": {
                    "prompt_tokens": inputs.shape[-1],
                    "completion_tokens": len(answer),
                },
            }

    @app.before_request
    def local_only():
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)

    @app.get("/health")
    def health():
        return jsonify(
            status="ready",
            model=cfg["llm"]["model_id"],
            revision=cfg["llm"]["revision"],
        )

    @app.post("/v1/chat/completions")
    def complete():
        body = request.get_json()
        if (
            not isinstance(body, dict)
            or body.get("model") != cfg["llm"]["model_id"]
            or not isinstance(body.get("messages"), list)
        ):
            abort(400)
        if not lock.acquire(blocking=False):
            return jsonify(error="Local LLM busy"), 409
        try:
            return jsonify(generator(body))
        except (ValueError, RuntimeError) as error:
            return jsonify(error=str(error)), 400
        finally:
            lock.release()

    return app


def llm_health(cfg):
    import urllib.request

    endpoint = cfg["llm_endpoint"].split("/v1/")[0] + "/health"
    try:
        with urllib.request.urlopen(endpoint, timeout=2) as response:
            result = json.load(response)
        if (
            result.get("model") != cfg["llm"]["model_id"]
            or result.get("revision") != cfg["llm"]["revision"]
        ):
            raise ValueError("Unexpected local LLM identity")
        return result
    except (OSError, ValueError) as error:
        return {"status": "unavailable", "reason": str(error)}
