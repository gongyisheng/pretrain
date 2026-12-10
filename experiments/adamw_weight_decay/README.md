# AdamW Weight-Decay Sweep

## Hypothesis

The best AdamW weight decay for this Qwen3 51M regime may differ from the `0.1` baseline. The fine sweep tests whether the token embedding, shared with the LM head, benefits from a different decay at hidden-matrix weight decay `0.05` and `0.1`.

## Setup

| Sweep | Config | Matrix weight decay | Fallback weight decay | Approx. parameters |
|---|---|---:|---:|---:|
| Coarse | `qwen3_51m_adamw_wd_0` | 0 | 0 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.01` | 0.01 | 0.01 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.02` | 0.02 | 0.02 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.05` | 0.05 | 0.05 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.1` | 0.1 | 0.1 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.2` | 0.2 | 0.2 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_0.5` | 0.5 | 0.5 | 50.93M |
| Coarse | `qwen3_51m_adamw_wd_1` | 1 | 1 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.05_fallback_wd_0.05` | 0.05 | 0.05 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.05_fallback_wd_0.1` | 0.05 | 0.1 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.05_fallback_wd_0.2` | 0.05 | 0.2 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.1_fallback_wd_0.05` | 0.1 | 0.05 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.1_fallback_wd_0.1` | 0.1 | 0.1 | 50.93M |
| Fine | `qwen3_51m_adamw_matrix_wd_0.1_fallback_wd_0.2` | 0.1 | 0.2 | 50.93M |

The matrix optimizer owns hidden matrices. The fallback optimizer owns the shared token embedding and output weight. Both decays apply only to parameters eligible for weight decay, while one-dimensional parameters use zero decay.

All runs use dense Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer and a 1% validation split. They use AdamW with β₁/β₂ `(0.9, 0.99)`, ε `1e-8`, sequence length 1024, effective batch size 256 (batch size 16 × accumulation 16), 50,000 steps, 13.1072B tokens, bf16, gradient clipping 1.0, and a cosine schedule from `1e-2` to `1e-5` with 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches and checkpoints run every 5,000 steps.

## Run

Each runner executes its configurations sequentially and forwards CLI arguments. Checkpoint directories use their YAML stem under `checkpoints/adamw_weight_decay/`, and their W&B names hyphenate the same stem in the `pretrain-adamw-weight-decay` project.

Check GPU usage and select a free device. The examples use GPU 0. Start with the coarse sweep to compare eight values shared by the matrix and fallback groups.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_weight_decay/run_coarse.sh
```

Then run the fine sweep to compare three fallback values at each of the two selected matrix values.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_weight_decay/run_fine.sh
```

For a 10k-step screen with the 50k-step cosine schedule, pass the early-stop override.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/adamw_weight_decay/run_fine.sh --training.early_stop=10000
```

To run a single configuration from scratch, pass its YAML directly.

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/adamw_weight_decay/qwen3_51m_adamw_matrix_wd_0.1_fallback_wd_0.05.yaml
```

## Results

### Coarse sweep

| Matrix weight decay | Fallback weight decay | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0 | 0 | — | — | Pending |
| 0.01 | 0.01 | — | — | Pending |
| 0.02 | 0.02 | — | — | Pending |
| 0.05 | 0.05 | — | — | Pending |
| 0.1 | 0.1 | — | — | Pending |
| 0.2 | 0.2 | — | — | Pending |
| 0.5 | 0.5 | — | — | Pending |
| 1 | 1 | — | — | Pending |

### Fine sweep

| Matrix weight decay | Fallback weight decay | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---:|---|
| 0.05 | 0.05 | — | — | Pending |
| 0.05 | 0.1 | — | — | Pending |
| 0.05 | 0.2 | — | — | Pending |
| 0.1 | 0.05 | — | — | Pending |
| 0.1 | 0.1 | — | — | Pending |
| 0.1 | 0.2 | — | — | Pending |

## Notes

- Compare validation loss and BPB at equal token counts.
- Compare fallback values within each fixed matrix weight decay, then compare the strongest setting from each matrix value.
- A screening run stops at 10k optimizer steps but retains the original 50k-step scheduler, so its learning-rate trajectory matches the prefix of a full run.
- Train selected finalists from scratch to 50k steps for the final comparison.
- The selected coefficients are conditional on the fixed β₁/β₂ values. Cross-check the strongest settings with the best pairs from the β sweep.
