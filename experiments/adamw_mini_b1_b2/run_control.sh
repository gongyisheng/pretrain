#!/bin/bash
# Run the two AdamW controls for the Qwen3-51M AdamW-mini beta sweep.
# Usage: nohup bash experiments/adamw_mini_b1_b2/run_control.sh > logs/adamw_mini_b1_b2_control.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for config in qwen3_51m_adamw_b1_0.9_b2_0.99 qwen3_51m_adamw_b1_0.99_b2_0.999; do
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/adamw_mini_b1_b2/${config}.yaml" "$@"
done
