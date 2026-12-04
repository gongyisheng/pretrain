#!/bin/bash
# Run the MuonH Nesterov comparison.
# Usage: nohup bash experiments/muonh_nesterov/run.sh > logs/muonh_nesterov.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

nesterov_states=(off on)

for nesterov_state in "${nesterov_states[@]}"; do
    config="qwen3_51m_muonh_nesterov_${nesterov_state}"
    echo "=== ${config} ==="
    echo "Started at: $(date)"
    uv run python scripts/train.py --config "experiments/muonh_nesterov/${config}.yaml" "$@"
    echo "Finished at: $(date)"
    echo ""
done

echo "=== MuonH Nesterov comparison complete ==="
