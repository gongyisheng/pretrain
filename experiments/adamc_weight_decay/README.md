# AdamC Weight-Decay Sweep

## Hypothesis

The best AdamC weight-decay coefficient for this Qwen3 51M training regime may differ from the AdamW baseline weight decay of `0.1` when β₁ and β₂ remain fixed at `(0.9, 0.99)`.
The fine sweep tests whether hidden matrices and the shared token embedding and LM head benefit from different decay coefficients.

## Setup

The coarse sweep uses the same weight decay for both parameter groups.

| Config | Optimizer | Weight decay | Approx. parameters |
|---|---|---:|---:|
| `qwen3_51m_adamw` | AdamW | 0.1 | 50.93M |
| `qwen3_51m_adamc_wd_0` | AdamC | 0 | 50.93M |
| `qwen3_51m_adamc_wd_0.01` | AdamC | 0.01 | 50.93M |
| `qwen3_51m_adamc_wd_0.02` | AdamC | 0.02 | 50.93M |
| `qwen3_51m_adamc_wd_0.05` | AdamC | 0.05 | 50.93M |
| `qwen3_51m_adamc_wd_0.1` | AdamC | 0.1 | 50.93M |
| `qwen3_51m_adamc_wd_0.2` | AdamC | 0.2 | 50.93M |
| `qwen3_51m_adamc_wd_0.5` | AdamC | 0.5 | 50.93M |
| `qwen3_51m_adamc_wd_1` | AdamC | 1 | 50.93M |

The fine sweep runs all nine combinations. AdamC applies corrected decay to hidden matrices, and AdamW applies fallback decay to the shared embedding and LM head.

| Config pattern | Matrix weight decay | Fallback weight decay | Approx. parameters |
|---|---|---|---:|
| `qwen3_51m_adamc_matrix_wd_{matrix}_fallback_wd_{fallback}` | 0.05, 0.1, 0.2 | 0.05, 0.1, 0.2 | 50.93M |

All runs use dense Qwen3 51M with GQA (8 query heads, 4 KV heads), QK normalization, and attention sinks enabled. Training uses OpenWebText with the custom 50K BPE tokenizer and a 1% validation split.

Both optimizers use β₁/β₂ `(0.9, 0.99)` and ε `1e-8`. Training uses sequence length 1024, effective batch size 256 (batch size 16 × accumulation 16), 262,144 tokens per update, 50,000 steps, and 13.1072B tokens total. All runs use CUDA, bf16, whole-model compilation, gradient clipping 1.0, and a cosine schedule from `1e-2` to `1e-5` with 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches, checkpoints every 5,000 steps, and logging every 10 steps.

## Run

The coarse runner executes the AdamW baseline followed by all eight AdamC coefficients. Both runners forward CLI arguments to each run. Each configuration has its own checkpoint directory under `checkpoints/adamc_weight_decay/` and its own run name in the `pretrain-adamc-weight-decay` W&B project.

Check GPU usage, then run the sweep on a free device.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_weight_decay/run_coarse.sh
```

Run the fine sweep on a free device (GPU 0 in this example).

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_weight_decay/run_fine.sh
```

For a 10k-step screen that keeps the 50k-step cosine schedule, pass an early-stop override.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamc_weight_decay/run_fine.sh --training.early_stop=10000
```

To run a single configuration from scratch, pass its YAML directly.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/adamc_weight_decay/qwen3_51m_adamc_matrix_wd_0.1_fallback_wd_0.05.yaml
```

## Results

### Coarse sweep

| Optimizer | Weight decay | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---|
| AdamW | 0.1 | — | — | Pending |
| AdamC | 0 | — | — | Pending |
| AdamC | 0.01 | — | — | Pending |
| AdamC | 0.02 | — | — | Pending |
| AdamC | 0.05 | — | — | Pending |
| AdamC | 0.1 | — | — | Pending |
| AdamC | 0.2 | — | — | Pending |
| AdamC | 0.5 | — | — | Pending |
| AdamC | 1 | — | — | Pending |

### Fine sweep

| Matrix weight decay | Fallback weight decay | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0.05 | 0.05 | — | — | Pending |
| 0.05 | 0.1 | — | — | Pending |
| 0.05 | 0.2 | — | — | Pending |
| 0.1 | 0.05 | — | — | Pending |
| 0.1 | 0.1 | — | — | Pending |
| 0.1 | 0.2 | — | — | Pending |
| 0.2 | 0.05 | — | — | Pending |
| 0.2 | 0.1 | — | — | Pending |
| 0.2 | 0.2 | — | — | Pending |

## Notes

- One-dimensional parameters use zero decay in every run. Fine sweep pairs with equal coefficients reproduce the corresponding coarse AdamC settings.
- Compare validation loss and BPB at equal token counts.
- A screening run stops at 10k optimizer steps but retains the original 50k-step scheduler, so its learning-rate trajectory matches the prefix of a full run.
- Train selected finalists from scratch to 50k steps for the final comparison.
