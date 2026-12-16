# AdamH β₁/β₂ Sweep

## Hypothesis

The coarse sweep tests whether a shared β₁/β₂ pair improves validation loss over `(0.9, 0.99)`. The fine sweep tests whether tuning AdamW separately improves validation loss when AdamH stays at `(0.95, 0.99)`.

## Setup

Each sweep runs all nine combinations of β₁ ∈ {0.9, 0.95, 0.99} and β₂ ∈ {0.95, 0.99, 0.999}.

| Sweep | Config pattern | AdamH matrix betas | AdamW fallback betas | Approx. parameters |
|---|---|---|---|---:|
| Coarse | `qwen3_51m_adamh_b1_{b1}_b2_{b2}` | (β₁, β₂) | (β₁, β₂) | 50.93M |
| Fine | `qwen3_51m_adamh_matrix_b1_0.95_b2_0.99_fallback_b1_{b1}_b2_{b2}` | (0.95, 0.99) | (β₁, β₂) | 50.93M |

All runs use fixed normal initialization with standard deviation 0.02. The dense Qwen3 51M setup uses OpenWebText with the custom 50K BPE tokenizer and a 1% validation split, seed 42, sequence length 1024, batch size 16 with 16 accumulation steps, bf16, and gradient clipping at 1.0. The 50,000-step cosine schedule uses peak learning rate `1e-2`, minimum `1e-5`, and 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches. Checkpoints are saved every 5,000 steps.

AdamH preserves each hidden matrix's initial Frobenius norm and applies zero weight decay. AdamW updates the tied embedding and LM head with weight decay 0.05 and the one-dimensional parameters with zero decay. Both optimizers use epsilon `1e-8`.

## Run

Check `nvidia-smi` and replace `0` with a free GPU index. Run either sweep from the repository root.

```bash
# Coarse sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/adamh_b1_b2/run_coarse.sh

# Fine sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/adamh_b1_b2/run_fine.sh
```

Each launcher runs its nine configs sequentially and forwards CLI arguments to every run. Each config has its own checkpoint directory under `checkpoints/adamh_b1_b2/` and run name in the `pretrain-adamh-b1-b2` W&B project.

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

Compare validation loss and bits per byte (BPB) at equal token counts.

- For the coarse sweep, compare each pair with `(0.9, 0.99)` and the matching pair in the [AdamC beta sweep](../adamc_b1_b2/).
- For the fine sweep, use fallback `(0.95, 0.99)` as the control. It repeats the coarse `(0.95, 0.99)` settings with a separate checkpoint directory and W&B run.
