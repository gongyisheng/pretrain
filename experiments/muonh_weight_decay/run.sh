#!/bin/bash
# Run the MuonH weight decay sweep.
# Usage: nohup bash experiments/muonh_weight_decay/run.sh > logs/muonh_weight_decay.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=()
weight_decays=(0 0.01 0.02 0.05 0.1 0.2 0.5 1)
for weight_decay in "${weight_decays[@]}"; do
    configs+=("qwen3_51m_muonh_wd_${weight_decay}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonh_weight_decay/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done
