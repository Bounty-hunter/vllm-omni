# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Measure HTTP latency for six 1024x1024 Turbo requests after two warmups."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

from contract import HERE, MODEL_ID, PNG_LEVEL, SIGMAS, cases, sha256, validate_model, write_json
from http_server import ROOT, serve, terminate
from PIL import Image

CLIENT = ROOT / "benchmarks/diffusion/diffusion_benchmark_serving.py"
CONFIG = HERE / "1024x1024_t2i_steps8.json"


def benchmark(url: str, out: Path, warmup: bool) -> dict:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    name = "warmup" if warmup else "prompts"
    count = cfg["num_warmups" if warmup else "num_prompts"]
    if count != len(cases(warmup)) or cfg["max_concurrency"] != 1 or cfg["model"] != MODEL_ID:
        raise ValueError("Unexpected Turbo benchmark configuration")
    if "output_compression" in cfg["extra_body"]:
        raise ValueError("Use the Images API default PNG encoding")
    body = dict(cfg["extra_body"], sigmas=SIGMAS)
    output = out / f"{name}.json"
    cmd = [
        sys.executable,
        str(CLIENT),
        "--base-url",
        url,
        "--endpoint",
        cfg["endpoint"],
        "--model",
        MODEL_ID,
        "--task",
        "t2i",
        "--dataset",
        cfg["dataset"],
        "--dataset-path",
        str(HERE / f"{name}.jsonl"),
        "--num-prompts",
        str(count),
        "--max-concurrency",
        "1",
        "--warmup-requests",
        "0",
        "--num-inference-steps",
        str(len(SIGMAS)),
        "--extra-body",
        json.dumps(body),
        "--output-file",
        str(output),
        "--disable-tqdm",
    ]
    if not warmup:
        cmd += ["--save-dir", str(out / "images")]
    write_json(out / f"{name}-command.json", cmd)
    with (out / f"{name}.log").open("wb") as log:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=900)
    data = json.loads(output.read_text(encoding="utf-8"))
    median = data["latency_median"]
    if data["completed_requests"] != count or data["failed_requests"] or not math.isfinite(median) or median <= 0:
        raise RuntimeError(f"Incomplete or invalid measurement: {output}")
    return data


def manifest(folder: Path) -> list[dict]:
    rows = cases()
    expected = [f"req_{i:04d}_0.png" for i in range(len(rows))]
    if sorted(p.name for p in folder.glob("req_*")) != expected:
        raise ValueError(f"Expected exactly six ordered PNGs in {folder}")
    result = []
    for filename, row in zip(expected, rows, strict=True):
        with Image.open(folder / filename) as image:
            if image.size != (1024, 1024) or image.mode != "RGBA" or image.format != "PNG":
                raise ValueError(f"{filename}: {image.size}, {image.mode}, {image.format}")
            result.append(
                dict(
                    file=filename,
                    seed=row["seed"],
                    size=list(image.size),
                    mode=image.mode,
                    rgba_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                )
            )
    return result


def run(model: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    inputs = [CLIENT, CLIENT.with_name("backends.py"), CONFIG, HERE / "prompts.jsonl", HERE / "warmup.jsonl"]
    write_json(
        output / "protocol.json",
        {
            "files": {p.name: sha256(p) for p in inputs},
            "assets": validate_model(model),
            "sigmas": SIGMAS,
            "png_level": PNG_LEVEL,
            "output_compression": None,
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "prompts": cases(),
            "warmup": cases(True),
        },
    )
    with serve(model, output) as url:
        benchmark(url, output, warmup=True)
        metrics = benchmark(url, output, warmup=False)
    write_json(output / "manifest.json", manifest(output / "images"))
    summary = {
        "model": MODEL_ID,
        "png_level": PNG_LEVEL,
        "output_compression": None,
        "completed_requests": metrics["completed_requests"],
        "failed_requests": metrics["failed_requests"],
        "latency_median_s": metrics["latency_median"],
        "latency_mean_s": metrics["latency_mean"],
        "throughput_qps": metrics["throughput_qps"],
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    run(args.model.resolve(), args.output.resolve())
