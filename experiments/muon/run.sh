#!/bin/bash
# Run the qwen3 51M Muon experiment: AdamW baseline then Muon LR sweep.
# Usage: nohup bash experiments/muon/run.sh > logs/muon.log 2>&1 &

set -e
cd "$(dirname "$0")/../.."

configs=(qwen3_51m_adamw)
for peak_lr in 2e-3 5e-3 1e-2 2e-2; do
    configs+=("qwen3_51m_muon_lr${peak_lr}")
done

for config in "${configs[@]}"; do
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muon/${config}.yaml"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== All muon qwen3 51m sweep runs complete ==="
