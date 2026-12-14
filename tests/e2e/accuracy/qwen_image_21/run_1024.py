# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Cold-start HTTP benchmark for Qwen-Image-2.1-Turbo, 1024x1024 T2I."""

import argparse
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from compare import compare, manifest
from contract import (
    DEFAULT_PNG_LEVEL,
    HERE,
    MODEL_ID,
    PNG_COMPRESSION,
    SIGMAS,
    cases,
    sha256,
    validate_model,
    write_json,
)

ROOT = HERE.parents[3]
CLIENT = ROOT / "benchmarks/diffusion/diffusion_benchmark_serving.py"
CONFIG = HERE / "1024x1024_t2i_steps8.json"


def benchmark(url: str, out: Path, warmup: bool, png_level: int = DEFAULT_PNG_LEVEL) -> float:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    name = "warmup" if warmup else "prompts"
    count = cfg["num_warmups" if warmup else "num_prompts"]
    if count != len(cases(warmup)) or cfg["max_concurrency"] != 1 or cfg["model"] != MODEL_ID:
        raise ValueError("Unexpected Turbo benchmark configuration")
    body = dict(cfg["extra_body"], sigmas=SIGMAS, output_compression=PNG_COMPRESSION[png_level])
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
    return median


def wait_ready(server: subprocess.Popen, url: str, log: Path) -> None:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited {server.returncode}, see {log}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Readiness failed, see {log}")


@contextmanager
def serve(engine: Path, model: Path, out: Path) -> Iterator[str]:
    out.mkdir()
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(engine), env.get("PYTHONPATH", "")])
    check = "import importlib.util; print(importlib.util.find_spec('vllm_omni').origin)"
    origin = subprocess.check_output([sys.executable, "-c", check], cwd=engine, env=env, text=True).strip()
    if Path(origin).resolve() != engine / "vllm_omni/__init__.py":
        raise RuntimeError(f"Unexpected server import: {origin}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "vllm_omni.entrypoints.cli.main",
        "serve",
        str(model),
        "--omni",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        MODEL_ID,
        "--enforce-eager",
        "--dtype",
        "bfloat16",
        "--num-gpus",
        "1",
        "--tensor-parallel-size",
        "1",
        "--usp",
        "1",
        "--max-num-seqs",
        "1",
    ]
    source = {"engine": str(engine), "command": cmd, "import": origin}
    if (engine / ".git").exists():
        for key, args in (("commit", ["rev-parse", "HEAD"]), ("status", ["status", "--short"])):
            source[key] = subprocess.check_output(["git", *args], cwd=engine, text=True).strip()
    write_json(out / "server.json", source)
    path = out / "server.log"
    print(f"Starting {out.name} from {engine}", flush=True)
    with path.open("wb") as log:
        server = subprocess.Popen(
            cmd, cwd=engine, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            wait_ready(server, url, path)
            yield url
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=30)


def measure(engine: Path, model: Path, out: Path, png_level: int) -> float:
    with serve(engine, model, out) as url:
        benchmark(url, out, warmup=True, png_level=png_level)
        median = benchmark(url, out, warmup=False, png_level=png_level)
        write_json(out / "manifest.json", manifest(out / "images"))
    print(f"{out.name} latency_median = {median:.6f} s", flush=True)
    return median


def run(
    model: Path,
    output: Path,
    candidate: Path | None,
    runs: int,
    png_level: int = DEFAULT_PNG_LEVEL,
    *,
    require_bitwise: bool = False,
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    inputs = [CLIENT, CLIENT.with_name("backends.py"), CONFIG, HERE / "prompts.jsonl", HERE / "warmup.jsonl"]
    write_json(
        output / "protocol.json",
        {
            "files": {p.name: sha256(p) for p in inputs},
            "assets": validate_model(model),
            "sigmas": SIGMAS,
            "png_level": png_level,
            "output_compression": PNG_COMPRESSION[png_level],
            "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            "prompts": cases(),
            "warmup": cases(True),
        },
    )
    engines = {"A": ROOT}
    if candidate:
        if candidate == ROOT:
            raise ValueError("Use separate baseline and candidate checkouts")
        engines["B"] = candidate
    orders = ["AB", "BA", "AB"] if candidate else ["A"] * runs
    samples = {k: [] for k in engines}
    repeatable = True
    identical = True
    for i, order in enumerate(orders, 1):
        for label in order:
            path = output / f"{label}{i}"
            samples[label].append(measure(engines[label], model, path, png_level))
        if i > 1:
            repeat = compare(output / "A1/images", output / f"A{i}/images")
            write_json(output / f"repeat-{i}.json", repeat)
            repeatable &= repeat["bitwise"]
        if candidate:
            pair = compare(output / f"A{i}/images", output / f"B{i}/images")
            write_json(output / f"pair-{i}.json", pair)
            identical &= pair["bitwise"]
    medians = {k: statistics.median(v) for k, v in samples.items()}
    summary = {
        "order": orders,
        "png_level": png_level,
        "output_compression": PNG_COMPRESSION[png_level],
        "latency_median_s": samples,
        "median_s": medians,
        "baseline_repeatable": repeatable if runs > 1 or candidate else None,
        "bitwise": repeatable and identical if runs > 1 or candidate else None,
        "require_bitwise": require_bitwise,
    }
    if candidate:
        ratio = medians["B"] / medians["A"]
        summary.update(
            reduction_pct=100 * (1 - ratio),
            performance_passed=ratio <= 0.5,
            candidate_bitwise=identical,
        )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary.get("performance_passed", True) or (require_bitwise and not summary["bitwise"]):
        raise SystemExit(1)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--png-level",
        type=int,
        choices=tuple(PNG_COMPRESSION),
        default=DEFAULT_PNG_LEVEL,
        help="PNG compression for all requests (default: 6). Use 0 for a separate diagnostic run.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--candidate", type=Path, help="Run AB, BA, AB against this checkout")
    group.add_argument("--smoke", action="store_true", help="Run a single unpaired measurement")
    parser.add_argument("--require-bitwise", action="store_true", help="Also enforce exact RGBA pixel equality")
    args = parser.parse_args()
    if args.smoke and args.require_bitwise:
        parser.error("--require-bitwise requires multiple runs")
    signal.signal(signal.SIGTERM, terminate)
    run(
        args.model.resolve(),
        args.output.resolve(),
        args.candidate.resolve() if args.candidate else None,
        1 if args.smoke else 3,
        args.png_level,
        require_bitwise=args.require_bitwise,
    )
