#!/bin/bash
# Sweep fallback AdamW epsilon with Muon epsilon fixed at 1e-6.
# Usage: nohup bash experiments/muon_eps/run_adam_eps.sh > logs/muon_adam_eps.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for epsilon in 1e-3 1e-6 1e-8 1e-10 1e-12 1e-15; do
    config="qwen3_51m_muon_muon_eps_1e-6_adam_eps_${epsilon}"
    echo "=== ${config} ==="
    uv run python scripts/train.py --config "experiments/muon_eps/${config}.yaml" "$@"
done
