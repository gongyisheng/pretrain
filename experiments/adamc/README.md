# AdamC Learning-Rate Sweep

Compare one AdamW baseline with four AdamC learning rates on Qwen3 51M / OpenWebText. AdamC follows [Defazio (2025)](https://arxiv.org/abs/2506.02285) and scales decoupled weight decay with the current learning rate.

## Hypothesis

AdamC correction for hidden matrix weights may improve validation loss at the `1e-2` schedule shared with AdamW. The AdamC sweep identifies its best peak learning rate for this training regime.

## Setup

All five runs use dense Qwen3 51M on OpenWebText with `tokenizers/custom_bpe_50k` and a 1% validation split. The model has width 512, 8 layers, GQA with 8 query and 4 KV heads, QK normalization, and MLP intermediate size 1536. Each run uses a batch size of 16, gradient accumulation of 16, 50,000 steps, 262,144 tokens per step, and 13.1072B tokens total. Adam β₁/β₂ is `(0.9, 0.99)` in both optimizer groups. The cosine schedule has 1,500 warmup steps and fixed `min_lr: 1e-5`.

| Config | Optimizer | Peak LR | Corrected decay groups | Approx. parameters |
|---|---|---:|---|---:|
| `qwen3_51m_adamw_lr1e-2` | AdamW | `1e-2` | None | 50.93M |
| `qwen3_51m_adamc_lr2e-3` | AdamC | `2e-3` | Matrix only | 50.93M |
| `qwen3_51m_adamc_lr5e-3` | AdamC | `5e-3` | Matrix only | 50.93M |
| `qwen3_51m_adamc_lr1e-2` | AdamC | `1e-2` | Matrix only | 50.93M |
| `qwen3_51m_adamc_lr2e-2` | AdamC | `2e-2` | Matrix only | 50.93M |

The AdamC runs correct decay on the hidden matrices. The tied token embedding and output head receive ordinary AdamW decay. This follows the paper's Transformer experiment, which applies the correction to hidden linear layers and excludes the output layer. [Defazio, Section 6](https://arxiv.org/html/2506.02285v2#S6)

## Run

Prepare the dataset and tokenizer using the repository setup instructions. Check GPU usage, then select a free GPU:

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc/run.sh
```

Replace `0` with a free GPU index. The runner trains the AdamW `1e-2` baseline first, then the AdamC runs from `2e-3` through `2e-2`. Arguments are forwarded to all runs, for example `--no-wandb --training.early_stop=1000`. Each configuration has its own checkpoint directory and W&B run name under the `pretrain-adamc` project.

## Results

| Config | Peak LR | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---|
| `qwen3_51m_adamw_lr1e-2` | `1e-2` | — | — | Not run |
| `qwen3_51m_adamc_lr2e-3` | `2e-3` | — | — | Not run |
| `qwen3_51m_adamc_lr5e-3` | `5e-3` | — | — | Not run |
| `qwen3_51m_adamc_lr1e-2` | `1e-2` | — | — | Not run |
| `qwen3_51m_adamc_lr2e-2` | `2e-2` | — | — | Not run |

## Notes

- Compare `val/loss` and `val/bpb` between AdamW and AdamC at `1e-2` and equal token counts. Use the remaining AdamC runs to select an AdamC learning rate.
- AdamC and AdamW are identical at peak learning rate for corrected matrix weights. Their decay differs as the cosine schedule changes the learning rate.
