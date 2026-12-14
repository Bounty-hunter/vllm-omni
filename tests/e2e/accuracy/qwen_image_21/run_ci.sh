#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
if [[ $# != 3 || -z "$3" ]]; then
    echo "Usage: bash run_ci.sh MODEL NEW_OUTPUT CANDIDATE_DIR|--baseline-only" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
model=$(realpath -e "$1")
output=$(realpath -m "$2")
unset QWEN_IMAGE_21_BASELINE_ONLY QWEN_IMAGE_21_CANDIDATE
if [[ "$3" == --baseline-only ]]; then
    export QWEN_IMAGE_21_BASELINE_ONLY=1
else
    candidate=$(realpath -e "$3")
    [[ "$candidate" != "$root" && -f "$candidate/vllm_omni/__init__.py" ]] || exit 2
    export QWEN_IMAGE_21_CANDIDATE="$candidate"
fi
[[ -f "$model/model_index.json" && ! -e "$output" ]] || {
    echo "Expected a local model directory and a fresh output path" >&2
    exit 2
}
mkdir -p "$output"
cd "$root"
export QWEN_IMAGE_21_MODEL="$model" QWEN_IMAGE_21_OUTPUT="$output"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
exec python -m pytest -sv --confcutdir="$here" "$here/test_qwen_image_21.py" \
    --junitxml="$output/pytest.xml" -m "full_model and diffusion and npu and A2 and cards_1"
