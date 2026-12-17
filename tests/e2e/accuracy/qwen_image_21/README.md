# Qwen-Image-2.1-Turbo 单卡 CI

在一张 Ascend A2 上测试当前检出的代码。性能与精度各自启动一次本地 HTTP 服务，可单独运行，也可串行执行。模型为 `Qwen/Qwen-Image-2.1-Turbo`，固定 BF16、eager、1024×1024、原生 8 步、CPU 随机数生成器、`true_cfg_scale=1.0`、并发 1，每个请求生成一张 RGBA 图片。请求省略 `output_compression`，沿用主线图片接口默认值 100（PNG 压缩等级 0）。

## 运行

在已分配一张 A2 的 Linux 环境中，从仓库根目录执行。每次指定一个新的输出目录。最后一个参数可以省略，此时依次执行两个用例。

```bash
T=tests/e2e/accuracy/qwen_image_21
MODEL=/path/to/Qwen-Image-2.1-Turbo

bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-ci
bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-perf performance
bash "$T/run_ci.sh" "$MODEL" /tmp/qwen-turbo-accuracy accuracy
```

测试入口为 [test_turbo_http.py](turbo/test_turbo_http.py)。根目录下的 `pytest.xml` 记录所选用例的状态与执行时间，详细数据位于输出目录的对应子目录中。

## 性能

[run_1024.py](turbo/run_1024.py) 使用 [HTTP benchmark](../../../../benchmarks/diffusion/diffusion_benchmark_serving.py) 访问 `/v1/images/generations`。先用 [2 条预热请求](turbo/warmup.jsonl) 预热服务，再串行执行 [6 条正式请求](turbo/prompts.jsonl)。统计从客户端构造请求到收到并解析完整 JSON 的时延，包含服务端推理、PNG 编码和传输，排除服务启动、预热、客户端图片解码及落盘。

- `performance/summary.json` 保存正式请求的中位时延 `latency_median_s`、平均时延 `latency_mean_s`、吞吐量 `throughput_qps` 和成功、失败请求数。
- `performance/prompts.json` 为 benchmark 原始输出，`performance/warmup.json` 单独记录预热。目录内另有请求配置、服务日志和六张图片。
- 请求失败、请求数或图片格式异常、缺图和无效时延会使测试失败。时延只报告实测值。

## 精度

[run_accuracy.py](turbo/run_accuracy.py) 沿用 [main 文生图用例](https://github.com/vllm-project/vllm-omni/blob/a58953abfdac504571ebecbce01f07b764beb2f9/tests/e2e/accuracy/qwen_image_21/contract.py) 的提示词和 seed 42，使用 Turbo 权重和 8 个原生 sigma。

> A ceramic teapot on a wooden table, warm natural window light, detailed photograph.

测试服务完成请求并退出后，[独立 Diffusers 进程](turbo/run_reference.py) 使用同一套权重和输入生成参考图。两张图都应为 1024×1024 RGBA。按 [Ascend 文生图阈值](turbo/thresholds.json) 判定，要求 SSIM ≥ 0.99 且 PSNR ≥ 40 dB，同时记录归一化 alpha MAE。结果写入 `accuracy/accuracy.json`，原图和参考图分别保存在 `accuracy/native.png` 和 `accuracy/reference/req_0000_0.png`。

## 运行环境

使用带有仓库测试依赖的 Ascend A2 环境，独立参考进程要求 Diffusers 0.42.0。本用例与同目录的主线 Qwen-Image 2.1 测试相互独立。服务端和基准客户端使用当前检出的版本。请保留两组的原始请求、性能汇总、精度报告和 pytest 回执。

## 比较规则

优化前后采用相同的权重、硬件、输入、采样和 HTTP 返回格式。每组的正式请求必须全部成功，两组均需通过精度测试。降幅为 `1 - 优化后中位时延 / 基线中位时延`。对最佳候选单独重跑完整 CI，用复测值判定是否同时低于 3 秒且降幅至少 50%。本分支是教学验收基线，结果只代表该分支与候选的差异。
