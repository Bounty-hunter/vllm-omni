# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run main's Ascend T2I accuracy case with the native Turbo sampling schedule."""

import argparse
import base64
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import requests
from contract import HERE, MODEL_ID, OUTPUT_COMPRESSION, SIGMAS, T2I_CASE, validate_model, write_json
from http_server import serve, terminate
from PIL import Image


def scores(prediction: Image.Image, reference: Image.Image) -> dict:
    # Same metrics and RGBA normalization as main's Qwen-Image-2.1 accuracy test.
    import numpy as np

    from tests.e2e.accuracy.helpers import compute_image_ssim_psnr

    ssim, psnr = compute_image_ssim_psnr(prediction=prediction, reference=reference, compare_mode="RGBA")
    alpha = np.abs(np.asarray(prediction, dtype=np.float32)[..., 3] - np.asarray(reference, dtype=np.float32)[..., 3])
    if not math.isfinite(ssim) or math.isnan(psnr):
        raise ValueError("Non-finite image similarity")
    return {"ssim": ssim, "psnr_db": "inf" if psnr == math.inf else psnr, "alpha_mae": float((alpha / 255).mean())}


def evaluate(native: Path, reference: Path, policy: dict) -> dict:
    bounds = policy["t2i"]["Ascend"]
    if policy["status"] != "selected" or any(not math.isfinite(bounds[k]) for k in ("ssim", "psnr")):
        raise ValueError("Invalid Ascend T2I thresholds")
    with Image.open(native) as pred, Image.open(reference) as ref:
        for image in (pred, ref):
            if image.format != "PNG" or image.mode != "RGBA" or image.size != (1024, 1024):
                raise ValueError(f"Unexpected render: {image.format} {image.mode} {image.size}")
        metrics = scores(pred, ref)
    checks = {
        "ssim": metrics["ssim"] >= bounds["ssim"],
        "psnr": float(metrics["psnr_db"]) >= bounds["psnr"],
    }
    return {
        "case": "t2i",
        "model": MODEL_ID,
        "profile": "Ascend",
        "thresholds": bounds,
        "source": policy["source"],
        "metrics": metrics,
        "checks": checks,
        "accuracy_passed": all(checks.values()),
    }


def run(model: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    assets = validate_model(model)
    policy = json.loads((HERE / "thresholds.json").read_text(encoding="utf-8"))
    request = {
        "model": MODEL_ID,
        "prompt": T2I_CASE["prompt"],
        "seed": T2I_CASE["seed"],
        "size": f"{T2I_CASE['width']}x{T2I_CASE['height']}",
        "true_cfg_scale": 1.0,
        "n": 1,
        "output_format": "png",
        "output_compression": OUTPUT_COMPRESSION,
        "response_format": "b64_json",
        "generator_device": "cpu",
        "num_inference_steps": len(SIGMAS),
        "sigmas": SIGMAS,
    }
    write_json(output / "request.json", request)
    native = output / "native.png"
    (output / "native").mkdir()
    with serve(model, output / "native") as url:
        response = requests.post(f"{url}/v1/images/generations", json=request, timeout=900)
        response.raise_for_status()
        images = response.json()["data"]
        if len(images) != 1:
            raise ValueError("Expected exactly one answer")
        native.write_bytes(base64.b64decode(images[0]["b64_json"], validate=True))

    # Run independently after stopping the server, so both models fit on a single NPU.
    reference = output / "reference"
    env = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    with (output / "reference.log").open("wb") as log:
        subprocess.run(
            [sys.executable, str(HERE / "run_reference.py"), str(model), str(reference)],
            cwd=HERE,
            env=env,
            check=True,
            timeout=1200,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    info = json.loads((reference / "reference.json").read_text(encoding="utf-8"))
    if not info["device"].startswith("Ascend") or info["assets"] != assets:
        raise ValueError("Reference device or checkpoint mismatch")
    if info["requests"] != [T2I_CASE] or info["sigmas"] != SIGMAS or info["generator_device"] != "cpu":
        raise ValueError("Reference case mismatch")
    report = evaluate(native, reference / "req_0000_0.png", policy)
    write_json(output / "accuracy.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not report["accuracy_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, terminate)
    run(args.model.resolve(), args.output.resolve())
