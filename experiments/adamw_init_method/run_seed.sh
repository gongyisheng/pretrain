#!/bin/bash
# Sweep three seeds across the AdamW initialization methods.
# Usage: nohup bash experiments/adamw_init_method/run_seed.sh > logs/adamw_init_method_seed.log 2>&1 &

set -euo pipefail
cd "$(dirname "$0")/../.."

for seed in 3569 3927 7361; do
    for method in kaiming xavier lecun fixed_std_0.02; do
        stem="qwen3_51m_adamw_seed_${seed}_${method}"
        uv run python scripts/train.py --config "experiments/adamw_init_method/${stem}.yaml" "$@"
    done
done
