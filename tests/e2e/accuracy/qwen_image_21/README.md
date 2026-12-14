# Qwen-Image-2.1-Turbo 单卡基础版

这个分支用于从基础实现开始评估后续优化。它从上游 `f69b1f2b19cece03f6736c7da093ea25de0e24fd` 分出，修改了推理实现。引用结果时请标明本分支的提交号，和原始 day-0 的结果分列。

## 实现范围

- 对使用原生 8 个 `sample_sigmas` 的非量化 Turbo 权重，单卡 TP=SP=1 默认将 Q、K、V 分开加载和投影。每个去噪步计算完整序列，保留前缀时间步 0 和块因果掩码。两种执行模式都关闭跨步前缀 KV 复用，关闭 decode graph。
- 单卡 Turbo 的 DiT 用普通 `torch.nn.Linear` 做 Q、K、V、注意力输出和前馈网络投影。文生图直接调用 PyTorch `scaled_dot_product_attention`，和 Diffusers 一样分别处理带因果掩码的文本和可见全部键的图像。NPU 参考路径在 CPU 上构造位置频率，调用 Diffusers 的实数 RoPE。可在服务日志中查找 `Running Qwen-Image Turbo PyTorch SDPA for text and image`。平台初始化仍可打印默认后端名。显式指定注意力后端会切换实现，因此基线命令不传该选项。
- 保留 day-0 文本编码器、VAE、调度器、服务和平台的通用算子。没有调整采样步数、权重、分辨率或并发。BF16 舍入次序会影响像素，请重新生成并冻结本分支的基准图。早期试验提交中手写展开注意力得到的时延和图片不适用于当前实现。
- HTTP 客户端 `benchmarks/diffusion/{diffusion_benchmark_serving,backends}.py` 取自上游 `a58953abfdac504571ebecbce01f07b764beb2f9`。与 day-0 的差异涉及视频轮询，图片接口计时逻辑相同。场景选取该版 DFX 的 `1024x1024_t2i_steps8`，改为固定 JSONL 和并发 1。
- 精度沿用同版 [main 的 T2I 用例](https://github.com/vllm-project/vllm-omni/blob/a58953abfdac504571ebecbce01f07b764beb2f9/tests/e2e/accuracy/qwen_image_21/contract.py) 与 [Ascend 门槛](https://github.com/vllm-project/vllm-omni/blob/a58953abfdac504571ebecbce01f07b764beb2f9/tests/e2e/accuracy/qwen_image_21/thresholds.json)。这里换成 Turbo 权重、原生 8 步和 A2 的基础版 SDPA 路径。与上游非 Turbo 40 步结果分列。未重新标定阈值。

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

## 一次运行性能和精度 CI

从冻结的基线目录启动，保持两个副本的模型权重和依赖一致。需要安装仓库的 pytest 测试依赖。在已分配一张 A2 的环境里选择以下一条命令。

```bash
# 建立基线。测三轮 HTTP 并判断基础版精度。
bash "$T/run_ci.sh" "$MODEL" "$OUT/base" --baseline-only

# 评估优化。A 为当前基线，B 为候选副本。精度检查运行 B 和独立 Diffusers。
bash "$T/run_ci.sh" "$MODEL" "$OUT/paired" /path/to/candidate
```

两条 pytest 用例在同一张卡上串行运行，各自启动服务。两项均通过时命令返回 0。每次使用新的输出目录，保留 `pytest.xml`、原始 JSON、日志和图片。单测基础版只能建立性能读数，不能证明优化达标。

| 用例 | 数据和判定 | 输出文件 |
| --- | --- | --- |
| `test_turbo_http_performance` | A/B 配对测量的三轮中位数，目标为候选时延 ≤ 同次基线的 50% | `performance/summary.json` |
| `test_qwen_image_21_matches_reference` | main 的单条 T2I 用例，对独立 Diffusers 参考图要求 SSIM ≥ 0.99 且 PSNR ≥ 40 dB | `accuracy/accuracy.json` |

**编码设置**　基线、候选、预热、精度请求和 Diffusers 对照统一使用 PNG 等级 6。图片 API 显式发送 `output_compression=33`，即 `9 - 33 // 11 = 6`。未改服务全局默认值。诊断时可分别给性能和 Diffusers 脚本加 `--png-level 0`，这组结果单独记录。

**逐字节检查**　性能脚本保存 A 的跨轮复现结果和 A/B 的 18 对 RGBA 比较。默认只记录像素差异。若验收要求完全无损，在候选命令前加 `QWEN_IMAGE_21_REQUIRE_BITWISE=1`，要求 A 自身可复现且所有配对图片完全一致。通过 SSIM 和 PSNR 只说明指定用例的相似度达标。

## 分开复测

```bash
# 单测基线时，省略 --candidate 及其路径。
python "$T/run_1024.py" "$MODEL" "$OUT/perf" --candidate /path/to/candidate
python "$T/run_accuracy.py" "$MODEL" "$OUT/acc" --candidate /path/to/candidate
```

### HTTP 性能

用 AB、BA、AB 的顺序为每个测量单元重新启动服务。单测基础版时依次测三轮 A，可用 `--smoke` 快速测一轮。每轮启动 BF16 eager 服务，先用 seed 30、31 预热，再按 seed 42–47 顺序请求 `/v1/images/generations`。固定 1024×1024、单请求单图、并发 1、CPU 随机数生成器、`true_cfg_scale=1.0` 和 8 个原生 sigmas。客户端计时包括发送请求、模型推理、PNG 编码、传输和 JSON 解析，排除模型加载、独立预热、客户端解码和落盘。

取每轮六条正式请求的 `latency_median`，再取三轮中位数，单位为秒。配对汇总给出 `reduction_pct` 和 `performance_passed`。缺图、尺寸或模式错误、请求失败都会报错。单独运行性能命令时用 `--require-bitwise` 附加无损要求。

### 独立精度

输入为 seed 42，1024×1024，无负向提示，`true_cfg_scale=1.0`。

> A ceramic teapot on a wooden table, warm natural window light, detailed photograph.

这条请求与性能集的红茶壶不同，不计入 HTTP 时延。测试进程先调用被测服务，停止后再用同一份 Turbo 权重在独立进程生成 Diffusers 参考图。使用 CPU 随机数生成器、相同的 8 个 sigma 和 BF16，保留 main 的 NPU RoPE 兼容处理。两张图都必须为 1024×1024 RGBA。用四通道归一化像素计算 SSIM、PSNR。记录 alpha MAE 和 bitwise 供诊断。结果写入 `accuracy.json` 后按 `thresholds.json` 的两项下限判定。

### 可选的六图对照

```bash
python "$T/bench_diffusers.py" "$MODEL" "$OUT/df"
python "$T/run_reference.py" "$MODEL" "$OUT/reference"
python "$T/compare.py" "$OUT/reference" "$OUT/base/performance/A1/images" "$OUT/similarity.json" --similarity
```

`bench_diffusers.py` 每次加载一次模型，分别报告加载、同步包围 `pipe()` 的推理时间和本地轻量 HTTP 时延。六图相似度用于诊断。正式精度 CI 单独运行上面的 main 用例。

## 手动 Buildkite 入口

分支包含单独的 [A2 流水线](../../../../.buildkite/npu/test-qwen-image-21-turbo.yml)。它不会随推送触发，也不会修改共享 nightly。流水线在基线提交运行，使用仓库的 `a2b3_npu_1` 预设。需要兼容该基线的 A2 CI 镜像、已挂载的模型目录 `QWEN_IMAGE_21_MODEL` 和当前 fork 上可信的候选完整提交号 `QWEN_IMAGE_21_CANDIDATE_SHA`。在配置好的 Buildkite 环境中先预览，按需上传。

```bash
PIPELINE=.buildkite/npu/test-qwen-image-21-turbo.yml
python3 .buildkite/common/scripts/upload_pipeline.py --all "$PIPELINE"
python3 .buildkite/common/scripts/upload_pipeline.py --upload --all "$PIPELINE"
```
