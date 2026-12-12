#!/bin/bash
# Run the Qwen3-51M MuonW baseline and MuonC learning-rate sweep.
# Usage: nohup bash experiments/muonc/run.sh > logs/muonc_51m.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_muonw)
for learning_rate in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_muonc_lr${learning_rate}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonc/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonW baseline and MuonC learning-rate sweep complete ==="
