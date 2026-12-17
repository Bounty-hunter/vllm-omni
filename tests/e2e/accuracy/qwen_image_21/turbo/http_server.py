# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Start the vLLM-Omni service from the current checkout for one CI test."""

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from contract import HERE, MODEL_ID, write_json

ROOT = HERE.parents[4]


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
def serve(model: Path, out: Path) -> Iterator[str]:
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    check = "import importlib.util; print(importlib.util.find_spec('vllm_omni').origin)"
    origin = subprocess.check_output([sys.executable, "-c", check], cwd=ROOT, env=env, text=True).strip()
    if Path(origin).resolve() != ROOT / "vllm_omni/__init__.py":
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
    source = {"checkout": str(ROOT), "command": cmd, "import": origin}
    if (ROOT / ".git").exists():
        for key, args in (("commit", ["rev-parse", "HEAD"]), ("status", ["status", "--short"])):
            source[key] = subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    write_json(out / "server.json", source)
    path = out / "server.log"
    print(f"Starting {out.name} from {ROOT}", flush=True)
    with path.open("wb") as log:
        server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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


def terminate(signum, frame):
    raise SystemExit(128 + signum)
