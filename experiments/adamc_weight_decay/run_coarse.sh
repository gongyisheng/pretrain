#!/bin/bash
# Run the coarse AdamC weight-decay sweep and AdamW baseline.
# Usage: nohup bash experiments/adamc_weight_decay/run_coarse.sh > logs/adamc_weight_decay_coarse.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamw)
for weight_decay in 0 0.01 0.02 0.05 0.1 0.2 0.5 1; do
    configs+=("qwen3_51m_adamc_wd_${weight_decay}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/adamc_weight_decay/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== Coarse AdamC weight-decay sweep complete ==="
