#!/bin/bash
# Compare per-head MuonH updates for attention projections on Qwen3 51M.
# Usage: nohup bash experiments/muonh_per_head/run.sh > logs/muonh_per_head.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for setting in no_per_head qk_per_head qkv_per_head; do
    config="qwen3_51m_muonh_${setting}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muonh_per_head/${config}.yaml" "$@"
done
