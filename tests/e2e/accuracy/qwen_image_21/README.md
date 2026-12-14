# Qwen-Image-2.1-Turbo 单卡基础版

这个分支用于从基础实现开始评估后续优化。它从上游 `f69b1f2b19cece03f6736c7da093ea25de0e24fd` 分出，修改了推理实现。引用结果时请标明本分支的提交号，和原始 day-0 的结果分列。

## 实现范围

- 对使用原生 8 个 `sample_sigmas` 的非量化 Turbo 权重，单卡 TP=SP=1 默认将 Q、K、V 分开加载和投影。每个去噪步计算完整序列，保留前缀时间步 0 和块因果掩码。两种执行模式都关闭跨步前缀 KV 复用，关闭 decode graph。
- 单卡 Turbo 的 DiT 用普通 `torch.nn.Linear` 做 Q、K、V、注意力输出和前馈网络投影。文生图直接调用 PyTorch `scaled_dot_product_attention`，和 Diffusers 一样分别处理带因果掩码的文本和可见全部键的图像。NPU 参考路径在 CPU 上构造位置频率，调用 Diffusers 的实数 RoPE。可在服务日志中查找 `Running Qwen-Image Turbo PyTorch SDPA for text and image`。平台初始化仍可打印默认后端名。显式指定注意力后端会切换实现，因此基线命令不传该选项。
- 保留 day-0 文本编码器、VAE、调度器、服务和平台的通用算子。没有调整采样步数、权重、分辨率或并发。BF16 舍入次序会影响像素，请重新生成并冻结本分支的基准图。早期试验提交中手写展开注意力得到的时延和图片不适用于当前实现。
- HTTP 客户端 `benchmarks/diffusion/{diffusion_benchmark_serving,backends}.py` 取自上游 `a58953abfdac504571ebecbce01f07b764beb2f9`。与 day-0 的差异涉及视频轮询，图片接口计时逻辑相同。场景选取该版 DFX 的 `1024x1024_t2i_steps8`，改为固定 JSONL 和并发 1。
- 精度检查从同版 `tests/e2e/accuracy/qwen_image_21` 适配。使用 Turbo 的单文件文本编码器、处理器配置、8 步采样和 6 条输入。保留 NPU RoPE 兼容处理与 RGBA 指标。非 Turbo 40 步的阈值未在这套输入上校准。

## 环境

在已分配一张 Ascend 设备的 Linux 环境中，从仓库根目录执行。使用绝对路径，输出目录必须是新目录。使用同一份完整的本地 Turbo 权重和一致的依赖。

验证环境使用 Python 3.12.13、torch 2.10.0+cpu、torch-npu 2.10.0.post7、Transformers 5.19.0 和 Diffusers 0.42.0。原始 day-0 需匹配 vLLM 0.31.0（`db9527a46873454610df6dbedf79a36d6bf1a7f6`）。测试环境的 vLLM-Ascend 0.31.0rc1 在 `patch_swa_bounded_replay.py` 中将新增的 dataclass 字段声明为 `dataclasses.field(default_factory=factory, kw_only=True)`，以兼容 day-0 的请求类。该兼容修改位于独立依赖目录。相似度评估还需 torchmetrics（验证版本 1.8.2）和 lightning-utilities（0.15.2）。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
T=tests/e2e/accuracy/qwen_image_21
MODEL=/path/to/Qwen-Image-2.1-Turbo
OUT=/path/to/new-results
```

## 测基础版

```bash
python "$T/run_1024.py" "$MODEL" "$OUT/base"
```

默认重启服务三次。单轮验证可加 `--smoke`。每轮启动 BF16 eager 服务，先用 seed 30、31 预热，再按 seed 42–47 顺序请求 `/v1/images/generations`。固定 1024×1024、单请求单图、CPU 随机数生成器、`true_cfg_scale=1.0` 和模型原生 sigmas。客户端从构造请求计时到接收并解析 JSON，包含 PNG 编码与传输，排除模型加载、独立预热、客户端解码和落盘。

`base/summary.json` 给出三轮 `latency_median` 和它们的中位数，单位秒。每轮子目录保存命令、服务日志、原始指标和图像。跨轮比较检查 1024×1024、RGBA 模式和每个像素字节。丢图、失败请求或不一致都会报错。

## 单独评估 Diffusers

```bash
python "$T/bench_diffusers.py" "$MODEL" "$OUT/df1"
python "$T/run_reference.py" "$MODEL" "$OUT/reference"
python "$T/compare.py" "$OUT/reference" "$OUT/base/A1/images" "$OUT/similarity.json" --similarity
```

- `bench_diffusers.py` 每次重新加载一遍模型。用相同的客户端和请求访问本地轻量 HTTP 服务。内部用 NPU 同步包围 `pipe()`，直接返回 PIL 图片。分别报告加载、推理和 HTTP 耗时。保留 Diffusers 默认缓存和注意力，仅适配 NPU 复数 RoPE。HTTP 服务的实现与 vLLM-Omni 不同。
- `run_reference.py` 独立生成对齐参考图，按 main 的方式在设备上重建文本编码器 RoPE 缓冲区，使用原生 SDPA 和 NPU 内部格式。参考图用于诊断。相似度报告给出逐图 SSIM、PSNR、alpha MAE 和像素相等性，不应用非 Turbo 阈值。

## 对齐 PNG 编码的对照实验

原始请求不指定压缩率。vLLM-Omni 默认 PNG 等级为 0，PIL 默认等级为 6。两者都无损，编码耗时和传输量不同。比较两个 HTTP 服务时可显式传同一个等级，和默认请求分开记录。以下示例使用等级 6，换用等级 0 时两条命令都要调整。

```bash
python "$T/run_1024.py" "$MODEL" "$OUT/omni-png6" --png-level 6
python "$T/bench_diffusers.py" "$MODEL" "$OUT/df-png6" --png-level 6
```

等级 6 和 0 分别对应图片接口的 `output_compression=33` 和 `100`。比较基线和候选时，测试脚本对两侧使用相同配置。

## 后续优化验收

从这个分支的冻结提交另建候选副本。只在候选副本上优化，保留原始测试入口、输入和依赖。回到基线目录执行以下命令。

```bash
python "$T/run_1024.py" "$MODEL" "$OUT/paired" --candidate /path/to/candidate
```

按 AB、BA、AB 各启动两个独立服务，A 为本分支，B 为候选。每轮对 6 张图片逐字节比较。A 三轮须可复现，18 对图片须完全一致，且 B 的三轮中位数须不超过 A 的 50%。脚本保存报告后以退出码表示结果。单独检查两组产物时可执行以下命令。

```bash
python "$T/compare.py" "$OUT/paired/A1/images" "$OUT/paired/B1/images" "$OUT/bitwise.json"
```
