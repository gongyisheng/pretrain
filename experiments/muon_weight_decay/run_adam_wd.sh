#!/bin/bash
# Run the AdamW weight-decay sweep with Muon weight decay fixed at 0.1.
# Usage: nohup bash experiments/muon_weight_decay/run_adam_wd.sh > logs/muon_weight_decay_adam_wd.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

adam_weight_decays=(0.05 0.1 0.2)

for adam_weight_decay in "${adam_weight_decays[@]}"; do
    config="qwen3_51m_muon_wd_0.1_adam_wd_${adam_weight_decay}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muon_weight_decay/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== AdamW weight-decay sweep complete ==="
