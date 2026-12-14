# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Opt-in, serial Turbo acceptance on one Ascend A2. See README.md."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
pytestmark = [
    pytest.mark.full_model,
    pytest.mark.diffusion,
    pytest.mark.npu,
    pytest.mark.A2,
    pytest.mark.cards_1,
    pytest.mark.skipif("QWEN_IMAGE_21_OUTPUT" not in os.environ, reason="Dedicated Turbo acceptance job only"),
]


def _run(script: str, case: str, report: str, *flags: str) -> dict:
    model = Path(os.environ["QWEN_IMAGE_21_MODEL"]).resolve()
    output = Path(os.environ["QWEN_IMAGE_21_OUTPUT"]).resolve() / case
    candidate = os.environ.get("QWEN_IMAGE_21_CANDIDATE")
    baseline_only = os.environ.get("QWEN_IMAGE_21_BASELINE_ONLY") == "1"
    if baseline_only == bool(candidate):
        pytest.fail("Choose exactly one: QWEN_IMAGE_21_CANDIDATE or QWEN_IMAGE_21_BASELINE_ONLY=1")
    cmd = [sys.executable, str(HERE / script), str(model), str(output), *flags]
    if candidate:
        engine = Path(candidate).resolve()
        if engine == ROOT or not (engine / "vllm_omni/__init__.py").is_file():
            pytest.fail(f"Expected a separate candidate checkout, got {engine}")
        cmd += ["--candidate", str(engine)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(cmd, env=env, cwd=ROOT)
    assert result.returncode == 0, f"{case} failed, see {output}"
    return json.loads((output / report).read_text(encoding="utf-8"))


def test_turbo_http_performance():
    """Run three baseline rounds or three paired rounds with a 50% reduction target."""
    flags = ["--require-bitwise"] if os.environ.get("QWEN_IMAGE_21_REQUIRE_BITWISE") == "1" else []
    report = _run("run_1024.py", "performance", "summary.json", *flags)
    assert report["png_level"] == 6 and report["output_compression"] == 33
    if os.environ.get("QWEN_IMAGE_21_CANDIDATE"):
        assert report["order"] == ["AB", "BA", "AB"]
        assert report["performance_passed"]
    else:
        assert report["order"] == ["A", "A", "A"]
    if flags:
        assert report["bitwise"]


def test_qwen_image_21_matches_reference():
    """Score the independent seed-42 T2I request against a fresh Diffusers reference."""
    report = _run("run_accuracy.py", "accuracy", "accuracy.json")
    assert report["accuracy_passed"], report
