# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Measure Diffusers pipeline time and local HTTP time on the same Turbo requests."""

import argparse
import base64
import io
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

from compare import manifest
from contract import DEFAULT_PNG_LEVEL, PNG_COMPRESSION, SIGMAS, cases, validate_model, write_json
from npu_reference import real_rope_on_npu
from run_1024 import benchmark


def measure(model: Path, output: Path, png_level: int) -> None:
    import torch
    import torch_npu  # noqa: F401
    from diffusers import QwenImage21Pipeline

    output.mkdir(parents=True, exist_ok=False)
    validate_model(model)
    device = torch.npu.get_device_name(0)
    start = time.perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(str(model), torch_dtype=torch.bfloat16, local_files_only=True).to("npu")
    torch.npu.synchronize()
    load_s = time.perf_counter() - start
    rows = []
    requests = cases(True) + cases()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/images/generations":
                self.send_error(404)
                return
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            expected = requests[len(rows)]
            assert (req["prompt"], req["seed"]) == (expected["prompt"], expected["seed"])
            assert req["size"] == "1024x1024" and req["n"] == 1 and req["sigmas"] == SIGMAS
            assert req["num_inference_steps"] == 8 and req["true_cfg_scale"] == 1.0
            assert req["output_compression"] == PNG_COMPRESSION[png_level]
            generator = torch.Generator(device="cpu").manual_seed(req["seed"])
            torch.npu.synchronize()
            t0 = time.perf_counter()
            result = pipe(
                prompt=req["prompt"],
                height=1024,
                width=1024,
                true_cfg_scale=1.0,
                num_inference_steps=8,
                sigmas=req["sigmas"],
                generator=generator,
                num_images_per_prompt=1,
                output_type="pil",
                output_resolution=1024,
            )
            torch.npu.synchronize()
            latency = time.perf_counter() - t0
            assert len(result.images) == 1 and len(pipe.scheduler.timesteps) == 8
            buffer = io.BytesIO()
            result.images[0].save(buffer, format="PNG", compress_level=png_level)
            payload = json.dumps({"data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode("ascii")}]}).encode()
            rows.append({"seed": req["seed"], "pipe_s": latency})
            print(rows[-1], flush=True)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with real_rope_on_npu(pipe.transformer), HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        server.timeout = 0.1
        # Keep the NPU context and the pipeline calls on the same thread.
        with ThreadPoolExecutor(max_workers=1) as pool:
            for warmup in (True, False):
                future = pool.submit(benchmark, url, output, warmup, png_level)
                while not future.done():
                    server.handle_request()
                http_s = future.result()
    if len(rows) != 8:
        raise RuntimeError("Incomplete Diffusers run")
    write_json(output / "manifest.json", manifest(output / "images"))
    summary = {
        "device": device,
        "png_level": png_level,
        "versions": {k: version(k) for k in ("torch", "torch-npu", "diffusers", "transformers")},
        "load_s": load_s,
        "warmups": rows[:2],
        "samples": rows[2:],
        "pipeline_median_s": statistics.median(r["pipe_s"] for r in rows[2:]),
        "http_median_s": http_s,
        "timesteps": pipe.scheduler.timesteps.tolist(),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--png-level",
        type=int,
        choices=tuple(PNG_COMPRESSION),
        default=DEFAULT_PNG_LEVEL,
        help="Match the benchmark PNG compression level (default: 6)",
    )
    args = parser.parse_args()
    measure(args.model.resolve(), args.output.resolve(), args.png_level)
