#!/bin/bash
# Run the MuonC fallback AdamW beta1/beta2 sweep.
# Usage: nohup bash experiments/muonc_b1_b2/run.sh > logs/muonc_b1_b2.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

beta1s=(0.9 0.95 0.99)
beta2s=(0.95 0.99 0.999)

configs=()
for beta1 in "${beta1s[@]}"; do
    for beta2 in "${beta2s[@]}"; do
        configs+=("qwen3_51m_muonc_b1_${beta1}_b2_${beta2}")
    done
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonc_b1_b2/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonC fallback AdamW beta1/beta2 sweep complete ==="
