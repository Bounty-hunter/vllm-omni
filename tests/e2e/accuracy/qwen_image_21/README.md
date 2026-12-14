# Qwen-Image-2.1-Turbo 单卡 CI

在一张 Ascend A2 上测试当前检出的代码。性能与精度各自启动一次本地 HTTP 服务，可单独运行，也可串行执行。模型为 `Qwen/Qwen-Image-2.1-Turbo`，固定 BF16、eager、1024×1024、原生 8 步、CPU 随机数生成器、`true_cfg_scale=1.0`、并发 1，每个请求生成一张 RGBA 图片。图片接口显式传入 `output_compression=33`，对应 PNG 等级 6。

## 运行

在已分配一张 A2 的 Linux 环境中，从仓库根目录执行。每次指定一个新的输出目录。最后一个参数可以省略，此时依次执行两个用例。

```bash
T=tests/e2e/accuracy/qwen_image_21
MODEL=/path/to/Qwen-Image-2.1-Turbo

bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-ci
bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-perf performance
bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-accuracy accuracy
```

测试入口为 [test_qwen_image_21.py](test_qwen_image_21.py)。根目录下的 `pytest.xml` 记录所选用例的状态与执行时间，详细数据位于输出目录的对应子目录中。

## 性能

[run_1024.py](run_1024.py) 使用 [HTTP benchmark](../../../../benchmarks/diffusion/diffusion_benchmark_serving.py) 访问 `/v1/images/generations`。先用 [2 条预热请求](warmup.jsonl) 预热服务，再串行执行 [6 条正式请求](prompts.jsonl)。统计从客户端构造请求到收到并解析完整 JSON 的时延，包含服务端推理、PNG 编码和传输，排除服务启动、预热、客户端图片解码及落盘。

- `performance/summary.json` 保存正式请求的中位时延 `latency_median_s`、平均时延 `latency_mean_s`、吞吐量 `throughput_qps` 和成功、失败请求数。
- `performance/prompts.json` 为 benchmark 原始输出，`performance/warmup.json` 单独记录预热。目录内另有请求配置、服务日志和六张图片。
- 请求失败、请求数或图片格式异常、缺图和无效时延会使测试失败。时延只报告实测值。

## 精度

[run_accuracy.py](run_accuracy.py) 沿用 [main 文生图用例](https://github.com/vllm-project/vllm-omni/blob/a58953abfdac504571ebecbce01f07b764beb2f9/tests/e2e/accuracy/qwen_image_21/contract.py) 的提示词和 seed 42，使用 Turbo 权重和 8 个原生 sigma。

> A ceramic teapot on a wooden table, warm natural window light, detailed photograph.

测试服务完成请求并退出后，[独立 Diffusers 进程](run_reference.py) 使用同一套权重和输入生成参考图。两张图都应为 1024×1024 RGBA。按 [Ascend 文生图阈值](thresholds.json) 判定，要求 SSIM ≥ 0.99 且 PSNR ≥ 40 dB，同时记录归一化 alpha MAE。结果写入 `accuracy/accuracy.json`，原图和参考图分别保存在 `accuracy/native.png` 和 `accuracy/reference/req_0000_0.png`。

## 运行环境

需要安装仓库的 pytest 测试依赖。已验证环境使用 Python 3.12.13、torch 2.10.0+cpu、torch-npu 2.10.0.post7、Transformers 5.19.0、Diffusers 0.42.0、torchmetrics 1.8.2、lightning-utilities 0.15.2 和 vLLM 0.31.0（`db9527a46873454610df6dbedf79a36d6bf1a7f6`）。该环境中 vLLM-Ascend 0.31.0rc1 的 `patch_swa_bounded_replay.py` 在独立依赖目录使用 `dataclasses.field(default_factory=factory, kw_only=True)` 兼容请求类。

[Buildkite 配置](../../../../.buildkite/npu/test-qwen-image-21-turbo.yml) 使用仓库的 `a2b3_npu_1` 预设，需兼容镜像和指向已挂载模型目录的 `QWEN_IMAGE_21_MODEL`。在配置好的 Buildkite 环境中可手动提交该任务。

```bash
python3 .buildkite/common/scripts/upload_pipeline.py --all --upload .buildkite/npu/test-qwen-image-21-turbo.yml
```
