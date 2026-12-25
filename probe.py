"""Compare PR #12978 on identical synthetic gather buffers. One CUDA device, no model load."""

import hashlib
import json
import os
import runpy
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import vllm
import vllm_omni
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan as H,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeExecutor as E,
)
from vllm_omni.diffusion.models.hunyuan_image3 import autoencoder as mod

root = Path(__file__).resolve().parent
out = Path(os.environ["H20_ARTIFACT_DIR"])
tree = Path.cwd()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert Path(vllm_omni.__file__).resolve().is_relative_to(tree)
assert Path(mod.__file__).resolve().is_relative_to(tree)
assert (
    sha(root / "base_autoencoder.py")
    == "f06a32fe50ceb98ac956d6287ccf18e75ae4263ebe826807e1c74090269be1d4"
)
assert (
    sha(mod.__file__)
    == "b46daed66428edf65a232ef517546ee409bce912409802905febae30b6e20057"
)
old = runpy.run_path(str(root / "base_autoencoder.py"))["AutoencoderKLConv3D"]


class Base:
    blend_h, blend_v, blend_t = old.blend_h, old.blend_v, old.blend_t


class Head:
    blend_h, blend_v, blend_t = H.blend_h, H.blend_v, H.blend_t
    _blend = staticmethod(H._blend)
    tile_latent_min_size = 24
    tile_sample_min_size = 384
    tile_overlap_factor = 0.25


env = dict(
    python=sys.version,
    torch=torch.__version__,
    cuda=torch.version.cuda,
    vllm=vllm.__version__,
    vllm_file=vllm.__file__,
    omni=vllm_omni.__file__,
    version=getattr(vllm_omni, "__version__", "unknown"),
    diffusers=version("diffusers"),
    transformers=version("transformers"),
    gpu=torch.cuda.get_device_name(0),
    cards=torch.cuda.device_count(),
)
print("ENV", env)
report = dict(env=env, commits=json.loads((root / "base.json").read_text()), cases={})
arms = {"A": Base(), "B": Head()}
e = E.__new__(E)
e.world_size = 4


def buffers(dtype, seed):
    arms["B"].dtype = dtype
    tasks, g = H.tile_split(
        arms["B"], torch.zeros((1, 32, 1, 64, 64), device="cuda", dtype=torch.float32)
    )
    assert g.grid_shape == (4, 4) and g.tile_spec == dict(
        row_limit=288, blend_extent=96
    )
    groups = e._balance_tasks(tasks, 4)
    seedgen = torch.Generator(device="cuda").manual_seed(seed)
    items = {}
    for task in tasks:
        h, w = task.tensor.shape[-2:]
        items[task.tile_id] = torch.randn(
            (1, 3, 4, h * 16, w * 16),
            device="cuda",
            generator=seedgen,
            dtype=torch.float16,
        )
    buffers = []
    metadata = []
    for group in groups:
        block, meta = e._pack_local_tiles(
            [(t.tile_id, items[t.tile_id]) for t in group],
            [max(map(len, groups)), 1, 3, 4, 384, 384],
            g,
            "cuda",
            dtype,
        )
        buffers.append(block)
        metadata.append(meta)
    storage = [torch.empty_like(t) for t in buffers]
    tilemap = e._unpack_tiles(
        metadata, storage, g, {t.tile_id: t.grid_coord for t in tasks}
    )
    assert len(tilemap) == 16 and tilemap[3, 3].shape[-2:] == (160, 160)

    def reset():
        for target, source in zip(storage, buffers):
            target.copy_(source)

    return g, tilemap, reset


def summary(rows, key):
    a = [r["ms"] for r in rows if r["arm"] == key]
    return dict(
        n=len(a),
        mean=statistics.mean(a),
        median=statistics.median(a),
        sd=statistics.stdev(a),
        min=min(a),
        max=max(a),
    )


with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    for dtype, n in [(torch.bfloat16, 24), (torch.float32, 12), (torch.float16, 12)]:
        rows = []
        errs = []
        warm = 4
        for i in range((n + warm) // 2):
            seed = 412 + i
            grid, tiles, reset = buffers(dtype, seed)
            reference = None
            for arm in "ABBA" if i % 2 == 0 else "BAAB":
                reset()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                mem = torch.cuda.memory_allocated()
                t = time.perf_counter_ns()
                result = H.tile_merge(arms[arm], tiles, grid)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - t) * 1e-6
                peak = torch.cuda.max_memory_allocated() - mem
                assert result.shape == (1, 3, 4, 1024, 1024) and result.dtype == dtype
                if i >= warm // 2:
                    rows.append(dict(seed=seed, arm=arm, ms=ms, peak_bytes=peak))
                if reference is None:
                    reference = result
                    assert torch.isfinite(reference).all()
                else:
                    errs.append(
                        dict(
                            seed=seed,
                            ne=int((result != reference).sum().item()),
                            abs_max=(result - reference).abs().max().item(),
                        )
                    )
                del result
            del reference, reset, tiles
        stats = {k: summary(rows, k) for k in arms}
        stats["speedup"] = stats["A"]["median"] / stats["B"]["median"]
        stats["max_abs"] = max(r["abs_max"] for r in errs)
        print("MERGE", dtype, stats, flush=True)
        report["cases"][str(dtype)] = dict(
            rows=rows, checks=errs, summary=stats, warmup_per_arm=warm
        )
        (out / "probe.json").write_text(json.dumps(report, indent=2))
    assert all(r["summary"]["max_abs"] == 0 for r in report["cases"].values()), (
        "nonzero differences, inspect report"
    )
