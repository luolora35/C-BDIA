#!/usr/bin/env bash
set -euo pipefail
# Usage: bash run_cbdia_all.sh /workspace/C-BDIA /workspace/models/stable-diffusion-v1-4 /workspace/results_davis60
suite_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$suite_dir/scripts/run_suite.py" --repo "${1:?Supply existing C-BDIA repository}" --model "${2:?Supply local SD1.4 model directory}" --output "${3:?Supply output directory}" --method cbdia --steps 50 --cache-threshold 0.14 --execute
