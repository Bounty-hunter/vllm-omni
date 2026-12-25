"""Real VAE, four ranks on a single CUDA host. Run from the PR checkout under torchrun."""

import hashlib
import json
import os
import runpy
import statistics
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from safetensors import safe_open
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan as Vae,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeExecutor,
)
from vllm_omni.diffusion.models.hunyuan_image3 import autoencoder
from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia.autoencoder_blocks import (
    ResnetBlock,
)
from vllm_omni.diffusion.models.hunyuan_image3.pipeline_hunyuan_image3 import (
    get_hunyuan_image3_post_process_func,
)

root = Path(__file__).resolve().parent
model = Path(os.environ["MODEL"])
out = Path(os.environ["OUT"]) / "vae4"
out.mkdir(exist_ok=True, parents=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert (
    sha(autoencoder.__file__)
    == "2b2dac4210bc544bb614e5890e7d182e6917a0f42bc8510932f8a2483aac7c6f"
)
assert (
    sha(root / "candidate.py")
    == "b46daed66428edf65a232ef517546ee409bce912409802905febae30b6e20057"
)
assert (
    sha(root / "base_autoencoder.py")
    == "f06a32fe50ceb98ac956d6287ccf18e75ae4263ebe826807e1c74090269be1d4"
)
actual = {
    "A": runpy.run_path(str(root / "base_autoencoder.py"))["AutoencoderKLConv3D"],
    "B": autoencoder.AutoencoderKLConv3D,
    "C": runpy.run_path(str(root / "candidate.py"))["AutoencoderKLConv3D"],
}
rank = int(os.environ["LOCAL_RANK"])
dev = torch.device("cuda", rank)
torch.cuda.set_device(dev)
dist.init_process_group("nccl", device_id=dev)
assert dist.get_world_size() == 4
cpu = dist.new_group(backend="gloo")
e = DistributedVaeExecutor.__new__(DistributedVaeExecutor)
e.group = dist.group.WORLD
e._error_group = cpu
e._error_status = torch.zeros((), dtype=torch.int32, device="cpu")
e.world_size = 4
e.rank = rank
e.set_parallel_size(4)
cfg = json.loads((model / "config.json").read_text())["vae"]
cfg.pop("_class_name", None)
with torch.device("meta"):
    vae = Vae(**cfg)
vae.distributed_executor = e
vae.use_spatial_tiling = True
for module in vae.modules():
    if isinstance(module, ResnetBlock):
        module.cudnn_benchmark = True
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
weights = {}
for shard in sorted({s for k, s in index.items() if k.startswith("vae.")}):
    with safe_open(model / shard, framework="pt", device="cpu") as fp:
        for k in fp.keys():
            if k.startswith("vae."):
                weights[k[4:]] = fp.get_tensor(k).to(dtype=torch.bfloat16)
vae.load_state_dict(weights, strict=True, assign=True)
vae.to(dev).eval()
assert vae.dtype == torch.bfloat16 and vae.is_distributed_enabled()


def select(arm):
    cls = actual[arm]
    for name in ("blend_h", "blend_v", "blend_t"):
        setattr(vae, name, types.MethodType(getattr(cls, name), vae))
    vae._blend = getattr(cls, "_blend", None)


post = get_hunyuan_image3_post_process_func(None)
report = dict(
    model=str(model),
    weights=len(weights),
    world=4,
    source=autoencoder.__file__,
    gpu=torch.cuda.get_device_name(),
    timings=[],
    comparisons=[],
    grid={},
    inputs=[],
)


def image(x):
    return post(x[0, :, 0])[0]


def decode(z):
    return vae.decode(z, return_dict=False)[0]


with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
    select("A")
    latents = []
    for i in range(4):
        src = (
            Path(os.environ.get("VAE_IMAGES", out.parent / "A/quality-images"))
            / f"{i}.png"
        )
        orig = (
            torch.from_numpy(np.array(Image.open(src).convert("RGB")))
            .to(dev)
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(2)
            / 127.5
            - 1
        )
        z = vae.encode(orig, return_dict=False)[0].mean.float().contiguous()
        assert z.shape == (1, 32, 1, 64, 64) and torch.isfinite(z).all()
        latents.append(z)
        report["inputs"].append(
            dict(
                png=sha(src),
                latent=hashlib.sha256(z.cpu().numpy().tobytes()).hexdigest(),
            )
        )
    tasks, g = vae.tile_split(latents[0])
    report["grid"] = dict(
        shape=g.grid_shape,
        tiles=len(tasks),
        spec=g.tile_spec,
        dtype=str(g.output_dtype),
        tasks_per_rank=[len(ts) for ts in e._balance_tasks(tasks, 4)],
    )
    assert g.output_dtype == torch.bfloat16 and g.grid_shape == (4, 4)
    if rank == 0:
        print("GPU VAE4", report["grid"], flush=True)
    for arm in "ABCCBA":
        select(arm)
        decode(latents[0])
    for i, z in enumerate(latents):
        ref = None
        for arm in ["A", "B", "C", "A"]:
            select(arm)
            v = decode(z)
            if rank == 0:
                assert v.shape == (1, 3, 1, 1024, 1024) and torch.isfinite(v).all()
                im = image(v)
                rgb = np.asarray(im)
                if ref is None:
                    im.save(out / f"{i}-base.png")
                    ref = v
                    pixels = rgb
                else:
                    tag = arm if arm != "A" else "repeat"
                    im.save(out / f"{i}-{tag}.png")
                    delta = np.abs(rgb.astype(np.int16) - pixels)
                    row = dict(
                        i=i,
                        arm=tag,
                        ne=int((v != ref).sum()),
                        max_abs=float((v - ref).abs().max()),
                        n=v.numel(),
                        rgb_ne=int((delta != 0).any(axis=-1).sum()),
                        rgb_max=int(delta.max()),
                        mse=float(np.mean(delta.astype(float) ** 2)),
                    )
                    report["comparisons"].append(row)
                    print("COMPARE", row, flush=True)
            dist.barrier()
    for turn, order in enumerate(["ABCCBA", "BCAACB", "CABBAC"] * 2):
        z = latents[turn % 4]
        for arm in order:
            select(arm)
            dist.barrier()
            torch.cuda.synchronize()
            t = time.perf_counter()
            v = decode(z)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            times = torch.tensor([ms], dtype=torch.float32, device=dev)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            if rank == 0:
                report["timings"].append(
                    dict(turn=turn, arm=arm, rank0_ms=ms, max_rank_ms=times.item())
                )
    if rank == 0:
        report["summary"] = {}
        for name in "ABC":
            values = [r["max_rank_ms"] for r in report["timings"] if r["arm"] == name]
            report["summary"][name] = dict(
                mean=statistics.mean(values),
                median=statistics.median(values),
                sd=statistics.stdev(values),
                n=len(values),
            )
        print("VAE4 STATS", report["summary"], flush=True)
        (out / "metrics.json").write_text(json.dumps(report, indent=2))
dist.destroy_process_group(cpu)
dist.destroy_process_group()
