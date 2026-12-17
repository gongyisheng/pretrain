# AdamC β₁/β₂ Sweep

## Hypothesis

The coarse sweep tests whether changing the shared AdamC and AdamW betas lowers validation loss. The fine sweep tests whether tuning the AdamW fallback alone helps when AdamC stays at `(0.9, 0.99)`.

## Setup

Each sweep covers all nine combinations of β₁ ∈ {0.9, 0.95, 0.99} and β₂ ∈ {0.95, 0.99, 0.999}.

| Sweep | Config pattern | AdamC matrix betas | AdamW fallback betas | Approx. parameters |
|---|---|---|---|---:|
| Coarse | `qwen3_51m_adamc_b1_{b1}_b2_{b2}` | (β₁, β₂) | (β₁, β₂) | 50.93M |
| Fine | `qwen3_51m_adamc_matrix_b1_0.9_b2_0.99_fallback_b1_{b1}_b2_{b2}` | (0.9, 0.99) | (β₁, β₂) | 50.93M |

All runs use fixed normal initialization with standard deviation 0.02. The dense Qwen3 51M setup uses OpenWebText with the custom 50K BPE tokenizer and a 1% validation split, seed 42, sequence length 1024, batch size 16 with 16 accumulation steps, bf16, and gradient clipping at 1.0. The 50,000-step cosine schedule uses peak learning rate `1e-2`, minimum `1e-5`, and 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches. Checkpoints are saved every 5,000 steps.

AdamC applies corrected weight decay of 0.1 to hidden matrices. AdamW updates the tied embedding and LM head with weight decay 0.05 and one-dimensional parameters with zero decay. Both optimizers use epsilon `1e-8`.

## Run

Run `nvidia-smi` and replace `0` with a free GPU index. Launch either sweep from the repository root.

```bash
# Coarse sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_b1_b2/run_coarse.sh

# Fine sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_b1_b2/run_fine.sh
```

Each launcher runs nine configs sequentially and forwards CLI arguments to every run. Each config has its own checkpoint directory under `checkpoints/adamc_b1_b2/` and run name in the `pretrain-adamc-b1-b2` W&B project.

## Results

### Coarse sweep

| Shared β₁ | Shared β₂ | Final validation loss | Final validation BPB | Status |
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

| Fallback β₁ | Fallback β₂ | Final validation loss | Final validation BPB | Status |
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

## Notes

Compare validation loss and bits per byte (BPB) at equal token counts. The `(0.9, 0.99)` control uses identical optimizer settings in both sweeps, with separate checkpoints and W&B runs.
