# HunyuanImage 3.0 VAE blending measurements

Supporting files for [vllm-omni PR 12978](https://github.com/vllm-project/vllm-omni/pull/12978). The model is [HunyuanImage-3.0-Instruct-Distil](https://huggingface.co/tencent/HunyuanImage-3.0-Instruct-Distil). See [revision and checkpoint identifiers](revisions.json).

| Label | Source | Used for |
| --- | --- | --- |
| A | [Base](https://github.com/vllm-project/vllm-omni/commit/7596dbb5b9cf5b4e0c84caf6873ee52f97055b1b) | HTTP, tile merge and VAE comparisons |
| B | [Initial vectorization](https://github.com/Bounty-hunter/vllm-omni/commit/17f708e7087621ae2977a574bc7313eeff4fe888) | HTTP, tile merge and VAE comparisons |
| C | [CUDA divisor fix](https://github.com/Bounty-hunter/vllm-omni/commit/a688d4f7e2fa9ee595584322ec5e96302bfa77f5) | Regression tests and the corrected blend implementation |

The HTTP records compare **A with B**. No corrected CUDA service measurement is claimed. The four-GPU VAE experiment used a candidate with the same Python syntax tree as C. The current head was separately tested on one H20-3e. All samples and measurements here concern image workloads.

## HTTP performance and generated images

Each host ran four fresh server processes in A/B/B2/A2 order, with B2 repeating B and A2 repeating A. Each process handled 32 measured requests at concurrency 4 after 2 warmups on Ascend or 4 on CUDA. The endpoint was `/v1/images/generations`, with 1024×1024 output, 8 steps, seed 42, guidance 2.5, TP1, Ulysses SP4, EP4, VAE4, tiling enabled, profiler disabled. Use the commands in the PR with the configurations below. The SKU labels in the source workload select the CI case. The table identifies the actual hardware.

| Hardware | Records | Settings and prompts | SSIM / PSNR | First base | First PR | Repeat PR | Repeat base |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 × Ascend 910B2, INT8 | [Raw](ascend-910b2/records.json) | [Inputs](ascend-910b2/requests.json) | [Scores](ascend-910b2/quality.json) | [A](ascend-910b2/A/) | [B](ascend-910b2/B/) | [B2](ascend-910b2/B2/) | [A2](ascend-910b2/A2/) |
| 4 × H20-3e, FP8 | [Raw](h20/records.json) | [Inputs](h20/requests.json) | [Scores](h20/quality.json) | [A](h20/A/) | [B](h20/B/) | [B2](h20/B2/) | [A2](h20/A2/) |
| 4 × L20X, FP8 | [Raw](l20x/records.json) | [Inputs](l20x/requests.json) | [Scores](l20x/quality.json) | [A](l20x/A/) | [B](l20x/B/) | [B2](l20x/B2/) | [A2](l20x/A2/) |

The 48 unmodified PNGs are from four extra fixed prompts sent after each timed run. The timed requests used the random dataset in the recorded configuration. The files are indexed in prompt order, starting at zero. The SHA256 list in each run identifies the corresponding images. We measured RGB SSIM with scikit-image, channel axis last, range 255. PSNR uses the same range. Full generations can vary between runs, including same-revision repeats.

The raw numeric fields were extracted without rounding. Machine paths, scheduler details, unrelated modality metrics and internal IDs were omitted. Checkpoint and tokenizer paths were replaced by public model names. The per-run request latencies, stage measurements and aggregate memory metrics are retained. To recompute latency and throughput, run this from the artifact root.

```bash
python - <<'PY'
import json, statistics
from pathlib import Path
for host in ('ascend-910b2', 'h20', 'l20x'):
    runs = json.loads((Path(host) / 'records.json').read_text())
    for arm in 'AB':
        rows = [runs[k]['raw'] for k in [arm, arm + '2']]
        latency = [s for row in rows for s in row['request_latencies_s']]
        assert len(latency) == 64 and sum(r['failed'] for r in rows) == 0
        print(host, arm, 'mean seconds', statistics.mean(latency),
              'images/s', len(latency) / sum(r['duration'] for r in rows))
PY
```

## Isolated VAE measurements

- [Ascend BF16 merge samples](ascend-910b2/merge.json) include eight timings per version and exact checks for four grids from [these four base images](ascend-910b2/A/).
- [Four-GPU H20-3e VAE timings and output comparisons](vae4/records.json) use the [H20 base images](h20/A/). The VAE re-encoded these images, then decoded identical posterior means using each blend implementation. [Output PNGs](vae4/) use the suffixes `base`, `repeat`, `B` and `C`. [Independent recomputation](vae4/verified.json) includes the differences. There are 12 interleaved timings per implementation after two warmups. Each sample uses the slowest of four synchronized ranks.
- [One-GPU merge probe](regression/merge.json) compares A and C with synthetic packed tiles. In this probe alone, the script's **B label denotes the corrected head C**, as recorded in its embedded commit metadata. The new CUDA regression assertions [failed twice on the prior module](regression/old.json) and [passed with the CPU tests on C](regression/fixed.json). Test entries were extracted from pytest XML.

### Reproduce the GPU probes

Use a Linux checkout containing all three commits. Set `INITIAL_SRC` and `FIXED_SRC` to absolute paths of B and C checkouts, `ART` to the absolute path of this evidence directory, and `MODEL` to the local GPU checkpoint. Use PyTorch 2.14.0+cu132, vLLM 0.35.0, diffusers 0.42.1 and transformers 5.22.0. The four-GPU script checks the committed file's SHA256 in place of the original candidate hash. The candidate and committed module differ only in explanatory comments.

```bash
set -eu
export MODEL OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OUT="$(mktemp -d)" H20_ARTIFACT_DIR="$(mktemp -d)"
export VAE_IMAGES="$ART/h20/A"
module=vllm_omni/diffusion/models/hunyuan_image3/autoencoder.py
git -C "$FIXED_SRC" show 7596dbb5b9cf5b4e0c84caf6873ee52f97055b1b:"$module" > "$ART/base_autoencoder.py"
git -C "$FIXED_SRC" show a688d4f7e2fa9ee595584322ec5e96302bfa77f5:"$module" > "$ART/candidate.py"
# Run with one visible H20.
(cd "$FIXED_SRC" && PYTHONPATH="$PWD" python "$ART/probe.py")
# Run with four visible H20s.
(cd "$INITIAL_SRC" && PYTHONPATH="$PWD" python -m torch.distributed.run --standalone --nproc-per-node=4 "$ART/vae4.py")
```

## Ascend image editing

[Edit prompt, conditioning image URLs and hashes](edit/inputs.json) · [Repository reference](https://github.com/vllm-project/vllm-omni/blob/17f708e7087621ae2977a574bc7313eeff4fe888/tests/assets/hunyuan_image3/hunyuan_image3_dit_distill_it2i_ref_npu.png) · [All scores and output hashes](edit/scores.json) · [Identical-tile replay](edit/merge.json)

| BF16 TP4 at 1280×720 | Base | Initial vectorization | SSIM ≥ 0.95 and PSNR ≥ 29 dB |
| --- | --- | --- | --- |
| Standard untiled case | [A](edit/A.png) | [B](edit/B.png) | Both pass |
| Native tiling | [At](edit/At.png) | [Bt](edit/Bt.png) | Both fail |
| VAE4 tiling | [A4](edit/A4.png) | [B4](edit/B4.png) | Both fail |

One case per configuration, two source images, seed 42, 8 steps and guidance 2.5. All comparisons used the same untiled reference. The standard case does not exercise tile blending. The separate tile replay reconstructed latents from images. The service's final DiT latents were unavailable.
