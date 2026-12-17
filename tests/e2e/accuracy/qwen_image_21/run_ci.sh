#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: bash run_ci.sh MODEL NEW_OUTPUT [performance|accuracy]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")/turbo" && pwd)
root=$(cd "$here/../../../../.." && pwd)
test_file="$here/test_turbo_http.py"
case "${3:-all}" in
    all) ;;
    performance) test_file+="::test_turbo_http_performance" ;;
    accuracy) test_file+="::test_qwen_image_21_matches_reference" ;;
    *) echo "Select performance, accuracy or all" >&2; exit 2 ;;
esac
model=$(realpath -e "$1")
output=$(realpath -m "$2")
[[ -f "$model/model_index.json" && ! -e "$output" ]] || {
    echo "Expected a local model directory and a fresh output path" >&2
    exit 2
}
mkdir -p "$output"
cd "$root"
export QWEN_IMAGE_21_MODEL="$model" QWEN_IMAGE_21_OUTPUT="$output"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
exec python -m pytest -sv --confcutdir="$here" "$test_file" \
    --junitxml="$output/pytest.xml" -m "full_model and diffusion and npu and A2 and cards_1"
