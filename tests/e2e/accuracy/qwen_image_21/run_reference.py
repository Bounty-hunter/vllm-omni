# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Independent NPU T2I reference adapted from main's Qwen-Image-2.1 worker."""

import argparse
from importlib.metadata import version
from pathlib import Path

from contract import SIGMAS, T2I_CASE, cases, validate_model, write_json
from npu_reference import real_rope_on_npu


def generate(model: Path, output: Path, *, main_t2i: bool = False) -> None:
    import torch
    import torch_npu  # noqa: F401 -- register the Ascend runtime
    from diffusers import QwenImage21Pipeline
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21AttnProcessor

    output.mkdir(parents=True, exist_ok=False)
    assets = validate_model(model)
    if version("diffusers") != "0.42.0":
        raise RuntimeError("This Turbo reference uses diffusers==0.42.0")
    torch.npu.config.allow_internal_format = True
    metadata = {
        "versions": {name: version(name) for name in ("torch", "torch-npu", "diffusers", "transformers")},
        "device": torch.npu.get_device_name(0),
        "assets": assets,
        "sigmas": SIGMAS,
        "use_kv_cache": True,
        "generator_device": "cpu",
        "requests": [T2I_CASE] if main_t2i else cases(),
    }
    pipe = QwenImage21Pipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16, local_files_only=True).to("npu")
    for name in ("text_encoder", "transformer", "vae"):
        assert getattr(pipe, name).dtype == torch.bfloat16
    # Native constructs the encoder under the loader's accelerator context.
    # Recreate only non-checkpoint RoPE buffers using the reference's own
    # constructors on that device, without copying any native tensors.
    vision = pipe.text_encoder.model.visual.rotary_pos_emb
    text = pipe.text_encoder.model.language_model.rotary_emb
    device = pipe.text_encoder.device
    with torch.device(device):
        if hasattr(vision, "config"):
            fresh_vision = type(vision)(vision.config)
        else:
            fresh_vision = type(vision)(vision.dim, vision.theta)
        fresh_text = type(text)(text.config)
    for target, source in ((vision, fresh_vision), (text, fresh_text)):
        for name, value in source.named_buffers():
            buffer = target.get_buffer(name)
            assert buffer.dtype == value.dtype == torch.float32
            buffer.copy_(value)
    pipe.transformer.set_attn_processor(QwenImage21AttnProcessor())
    pipe.transformer.set_attention_backend("native")
    with real_rope_on_npu(pipe.transformer):
        for i, row in enumerate(metadata["requests"]):
            result = pipe(
                prompt=row["prompt"],
                height=row["height"],
                width=row["width"],
                true_cfg_scale=1.0,
                sigmas=list(SIGMAS),
                num_inference_steps=len(SIGMAS),
                num_images_per_prompt=1,
                generator=torch.Generator(device="cpu").manual_seed(row["seed"]),
                output_type="pil",
                output_resolution=1024,
                use_kv_cache=True,
            )
            image = result.images[0]
            assert len(result.images) == 1 and image.size == (1024, 1024) and image.mode == "RGBA"
            image.save(output / f"req_{i:04d}_0.png")
            assert len(pipe.scheduler.timesteps) == len(SIGMAS)
            metadata["timesteps"] = pipe.scheduler.timesteps.tolist()
    write_json(output / "reference.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--main-t2i", action="store_true", help="Run the single T2I accuracy case from main")
    args = parser.parse_args()
    generate(args.model.resolve(), args.output.resolve(), main_t2i=args.main_t2i)
