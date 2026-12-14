# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Small, model-specific request and provenance contract shared with the worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen-Image-2.1-Turbo"
DEFAULT_PNG_LEVEL = 6
# The images API maps these inputs to Pillow levels using 9 - output_compression // 11.
PNG_COMPRESSION = {0: 100, 6: 33}
# Keep the exact 1024x1024 T2I prompt and seed from main's Qwen-Image 2.1 CI.
# This case is independent of the six prompts used for performance.
T2I_CASE = {
    "prompt": "A ceramic teapot on a wooden table, warm natural window light, detailed photograph.",
    "width": 1024,
    "height": 1024,
    "seed": 42,
}
SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]


def cases(warmup: bool = False) -> list[dict]:
    path = HERE / ("warmup.jsonl" if warmup else "prompts.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [r["seed"] for r in rows] != ([30, 31] if warmup else list(range(42, 48))):
        raise ValueError(f"Unexpected seeds in {path}")
    if any((r["width"], r["height"]) != (1024, 1024) or not r["prompt"] for r in rows):
        raise ValueError(f"Invalid 1024x1024 request in {path}")
    return rows


def write_json(path: Path, value: object) -> None:
    """Stdlib-only writer for the isolated reference worker (no serving imports)."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_model(model: Path) -> dict:
    """Check configs, tokenizers and every indexed shard before allocating weights."""
    files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "transformer/config.json",
        "text_encoder/config.json",
        "vae/config.json",
        "processor/tokenizer.json",
        "processor/tokenizer_config.json",
        "processor/processor_config.json",
        "text_encoder/model.safetensors",
        "processor/chat_template.jinja",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    name = "transformer/diffusion_pytorch_model.safetensors.index.json"
    index = model / name
    weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    assert weights, f"Empty weight index: {index}"
    files.append(name)
    files.extend(str(Path(name).parent / shard) for shard in sorted(set(weights.values())))
    result: dict[str, dict[str, int | str]] = {}
    for name in files:
        path = model / name
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty asset: {path}"
        result[name] = {"bytes": path.stat().st_size}
        if path.suffix != ".safetensors":
            result[name]["sha256"] = sha256(path)
    model_index = json.loads((model / "model_index.json").read_text(encoding="utf-8"))
    assert model_index["_class_name"] == "QwenImage21Pipeline", model_index
    assert model_index["sample_sigmas"] == SIGMAS, "Expected the native Turbo sampling grid"
    config = json.loads((model / "transformer/config.json").read_text(encoding="utf-8"))
    assert config["causal_condition"] is True, "Turbo requires causal conditioning"
    return {"path": str(model), "files": result}
