# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Turbo performance and image accuracy on one Ascend A2. See ../README.md."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
pytestmark = [
    pytest.mark.full_model,
    pytest.mark.diffusion,
    pytest.mark.npu,
    pytest.mark.A2,
    pytest.mark.cards_1,
    pytest.mark.skipif(
        "QWEN_IMAGE_21_OUTPUT" not in os.environ, reason="Set QWEN_IMAGE_21_OUTPUT to run the Turbo tests"
    ),
]


def _run(script: str, case: str, report: str) -> dict:
    model = Path(os.environ["QWEN_IMAGE_21_MODEL"]).resolve()
    output = Path(os.environ["QWEN_IMAGE_21_OUTPUT"]).resolve() / case
    cmd = [sys.executable, str(HERE / script), str(model), str(output)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    subprocess.run(cmd, env=env, cwd=ROOT, check=True)
    return json.loads((output / report).read_text(encoding="utf-8"))


def test_turbo_http_performance():
    """Measure six sequential HTTP requests on a warmed-up server."""
    report = _run("run_1024.py", "performance", "summary.json")
    assert report["png_level"] == 0 and report["output_compression"] is None
    assert report["completed_requests"] == 6 and report["failed_requests"] == 0
    assert report["latency_median_s"] > 0


def test_qwen_image_21_matches_reference():
    """Score the independent seed-42 T2I request against a fresh Diffusers reference."""
    report = _run("run_accuracy.py", "accuracy", "accuracy.json")
    assert report["accuracy_passed"], report
