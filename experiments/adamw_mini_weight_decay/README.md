# AdamW-mini Weight-Decay Sweep

## Hypothesis

Increasing AdamW-mini weight decay above the `0.05` baseline may lower validation loss by limiting growth in hidden matrix norms.

## Setup

| Config | AdamW-mini decay | AdamW fallback decay | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_adamw_mini_wd_0.02` | 0.02 | 0.05 | 50.93M |
| `qwen3_51m_adamw_mini_wd_0.05` | 0.05 | 0.05 | 50.93M |
| `qwen3_51m_adamw_mini_wd_0.1` | 0.1 | 0.05 | 50.93M |
| `qwen3_51m_adamw_mini_wd_0.2` | 0.2 | 0.05 | 50.93M |

AdamW-mini updates hidden attention and MLP matrices. It shares a second moment per query and key head and per value projection row. AdamW handles fallback parameters, including the tied embedding and output weight. Both optimizers use betas `(0.9, 0.99)` and epsilon `1e-8`. All four runs initialize linear and embedding weights from a normal distribution with fixed standard deviation `0.02`.

Each run trains Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer, a 1% validation split, seed 42, and bf16. Training uses sequence length 1024, batch size 16, and 16 gradient accumulation steps. The 50,000-step schedule warms up to `1e-2` over 1,500 steps and decays to `1e-5` with a cosine schedule. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, check GPU usage and substitute a free device index for 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_mini_weight_decay/run.sh
```

The launcher runs the four configs in table order and forwards CLI overrides to each run. Checkpoints go under `checkpoints/adamw_mini_weight_decay/<config>/`. The W&B project is `pretrain-adamw-mini-weight-decay`.

## Results

| AdamW-mini decay | Final validation loss | Final validation BPB |
|---:|---:|---:|
| 0.02 | — | — |
| 0.05 | — | — |
| 0.1 | — | — |
| 0.2 | — | — |

## Notes

Compare `val/loss` and `val/bpb` at equal token counts against the `0.05` run. The tied embedding uses `0.05` decay throughout the sweep. One-dimensional parameters use zero decay.
