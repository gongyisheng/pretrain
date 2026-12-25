#!/bin/bash
# Compare per-head MuonC updates for attention projections on Qwen3 51M.
# Usage: nohup bash experiments/muonc_per_head/run.sh > logs/muonc_per_head.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for setting in no_per_head qk_per_head qkv_per_head; do
    config="qwen3_51m_muonc_${setting}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muonc_per_head/${config}.yaml" "$@"
done
