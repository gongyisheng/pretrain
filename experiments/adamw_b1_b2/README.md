# AdamW β₁/β₂ Sweep

## Hypothesis

The coarse sweep tests whether a shared AdamW beta pair improves on the baseline `(0.9, 0.95)`. The fine sweep tests whether tuning the fallback betas independently lowers validation loss for either of two fixed matrix beta pairs.

## Setup

The coarse sweep shares β₁ ∈ {0.9, 0.95, 0.99} and β₂ ∈ {0.95, 0.99, 0.999} across both groups. For each fixed matrix pair, the fine sweep varies fallback β₁ ∈ {0.9, 0.95} and β₂ ∈ {0.95, 0.99, 0.999}.

| Sweep | Config pattern | Matrix betas | Fallback betas | Runs | Approx. parameters |
|---|---|---|---|---:|---:|
| Coarse | `qwen3_51m_adamw_b1_{b1}_b2_{b2}` | (β₁, β₂) | (β₁, β₂) | 9 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_b1_0.9_b2_0.99_fallback_b1_{b1}_b2_{b2}` | (0.9, 0.99) | (β₁, β₂) | 6 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_b1_0.95_b2_0.999_fallback_b1_{b1}_b2_{b2}` | (0.95, 0.999) | (β₁, β₂) | 6 | 50.93M |

The matrix group updates hidden attention and MLP weights. The fallback group updates the tied token embedding and LM head, normalization weights, and attention sinks. AdamW uses weight decay `0.05` for matrices and zero for vectors.

All runs use dense Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer and a 1% validation split. Each full run trains for 50,000 steps (13.1072B tokens) in bf16 with a sequence length of 1,024 and an effective batch size of 256 (batch size 16 × 16 accumulation steps).

The learning rate warms up to `1e-2` over 1,500 steps, then follows a cosine decay to `1e-5`. Training clips gradients at 1.0, evaluates on 100 batches every 100 steps, and saves a checkpoint every 5,000 steps.

## Run

Each launcher runs its configs sequentially and forwards CLI arguments to every run. Each config has a separate checkpoint directory under `checkpoints/adamw_b1_b2/` and a unique run name in the `pretrain-adamw-b1-b2` W&B project.

Run `nvidia-smi`, replace `0` with a free GPU index, and launch either sweep from the repository root.

```bash
# Coarse sweep (9 runs)
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_b1_b2/run_coarse.sh

# Fine sweep (12 runs)
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/adamw_b1_b2/run_fine.sh > logs/adamw_b1_b2_fine.log 2>&1 &
```

To screen each pair for 10,000 steps while keeping the 50,000-step cosine schedule, pass an early-stop override.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_b1_b2/run_coarse.sh --training.early_stop=10000
```

To train one pair from scratch, pass its YAML file directly to the trainer.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/adamw_b1_b2/qwen3_51m_adamw_b1_0.9_b2_0.95.yaml
```

## Results

### Coarse sweep

| β₁ | β₂ | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0.9 | 0.95 | — | — | Pending |
| 0.9 | 0.99 | — | — | Pending |
| 0.9 | 0.999 | — | — | Pending |
| 0.95 | 0.95 | — | — | Pending |
| 0.95 | 0.99 | — | — | Pending |
| 0.95 | 0.999 | — | — | Pending |
| 0.99 | 0.95 | — | — | Pending |
| 0.99 | 0.99 | — | — | Pending |
| 0.99 | 0.999 | — | — | Pending |

### Fine sweep

| Matrix (β₁, β₂) | Fallback β₁ | Fallback β₂ | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---:|---|
| (0.9, 0.99) | 0.9 | 0.95 | — | — | Pending |
| (0.9, 0.99) | 0.9 | 0.99 | — | — | Pending |
| (0.9, 0.99) | 0.9 | 0.999 | — | — | Pending |
| (0.9, 0.99) | 0.95 | 0.95 | — | — | Pending |
| (0.9, 0.99) | 0.95 | 0.99 | — | — | Pending |
| (0.9, 0.99) | 0.95 | 0.999 | — | — | Pending |
| (0.95, 0.999) | 0.9 | 0.95 | — | — | Pending |
| (0.95, 0.999) | 0.9 | 0.99 | — | — | Pending |
| (0.95, 0.999) | 0.9 | 0.999 | — | — | Pending |
| (0.95, 0.999) | 0.95 | 0.95 | — | — | Pending |
| (0.95, 0.999) | 0.95 | 0.99 | — | — | Pending |
| (0.95, 0.999) | 0.95 | 0.999 | — | — | Pending |

## Notes

- Compare validation loss and BPB at equal token counts.
- In each fine sweep block, the run with matching matrix and fallback betas repeats the corresponding coarse configuration as a control.
- A screening run stops at 10k optimizer steps but retains the original 50k-step scheduler, so its learning-rate trajectory matches the prefix of a full run.
- Train selected finalists from scratch to 50k steps for the final comparison.
