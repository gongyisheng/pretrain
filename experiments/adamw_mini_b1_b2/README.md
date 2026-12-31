# AdamW-mini β₁/β₂ Sweep

## Hypothesis

Changing how quickly AdamW-mini averages gradients and squared gradients may lower validation loss relative to the `(0.9, 0.99)` baseline. Two AdamW controls provide comparisons at matching matrix betas.

## Setup

| Config | Matrix optimizer | Matrix β₁ | Matrix β₂ | Runs | Approx. parameters |
|---|---|---|---|---:|---:|
| `qwen3_51m_adamw_mini_b1_{b1}_b2_{b2}.yaml` | AdamW-mini | 0.9, 0.95, 0.99 | 0.95, 0.99, 0.999 | 9 | 50.93M |
| `qwen3_51m_adamw_b1_0.9_b2_0.99.yaml` | AdamW | 0.9 | 0.99 | 1 | 50.93M |
| `qwen3_51m_adamw_b1_0.99_b2_0.999.yaml` | AdamW | 0.99 | 0.999 | 1 | 50.93M |

Only the hidden attention and MLP matrices use the betas in the table. AdamW-mini shares second moments per query and key head and per output row for other matrices. The AdamW controls track a second moment per element.

Matrix weight decay is `0.1` for the AdamW controls and `0.05` for AdamW-mini. All 11 runs use AdamW with fixed fallback betas `(0.9, 0.99)` and weight decay `0.05` on eligible fallback weights. The fallback group includes the tied embedding and output weight, normalization weights, and attention sinks. Both optimizers use epsilon `1e-8`. Linear and embedding weights use normal initialization with fixed standard deviation `0.02`.

Each run trains Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer, a 1% validation split, seed 42, and bf16. Sequences contain 1,024 tokens. Each optimizer step accumulates 16 batches of 16 sequences. The learning rate warms up to `1e-2` over 1,500 steps and follows a cosine schedule to `1e-5` at step 50,000. Evaluation covers 100 batches every 100 steps. Checkpoints are saved every 5,000 steps.

## Run

From the repository root, check GPU usage and replace `0` with a free device index.

```bash
nvidia-smi

# Nine AdamW-mini runs
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_mini_b1_b2/run.sh

# Two AdamW controls
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_mini_b1_b2/run_control.sh
```

Each launcher runs its configs in table order and forwards CLI overrides to each run. W&B logs go to `pretrain-adamw-mini-b1-b2`. Each run saves to `checkpoints/adamw_mini_b1_b2/<config>/`.

## Results

| Matrix optimizer | β₁ | β₂ | Final validation loss | Final validation BPB |
|---|---:|---:|---:|---:|
| AdamW-mini | 0.9 | 0.95 | — | — |
| AdamW-mini | 0.9 | 0.99 | — | — |
| AdamW-mini | 0.9 | 0.999 | — | — |
| AdamW-mini | 0.95 | 0.95 | — | — |
| AdamW-mini | 0.95 | 0.99 | — | — |
| AdamW-mini | 0.95 | 0.999 | — | — |
| AdamW-mini | 0.99 | 0.95 | — | — |
| AdamW-mini | 0.99 | 0.99 | — | — |
| AdamW-mini | 0.99 | 0.999 | — | — |
| AdamW | 0.9 | 0.99 | — | — |
| AdamW | 0.99 | 0.999 | — | — |

## Notes

Compare each AdamW control with the AdamW-mini run at the same matrix betas using `val/loss` and `val/bpb` at equal token counts. The AdamW-mini `(0.9, 0.99)` run matches the [weight-decay baseline](../adamw_mini_weight_decay/qwen3_51m_adamw_mini_wd_0.05.yaml).
