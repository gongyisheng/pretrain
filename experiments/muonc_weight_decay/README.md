# MuonC Weight-Decay Sweep

## Hypothesis

The best weight decay for MuonC hidden matrices may depend on the AdamW fallback decay. The coarse sweep fixes AdamW decay at 0.1. The fine sweep tests all nine combinations of three MuonC and three AdamW decay values.

## Setup

| Sweep | Config | MuonC matrix decay | AdamW fallback decay | Runs | Parameters |
|---|---|---|---|---:|---:|
| Coarse | `qwen3_51m_muonc_wd_<matrix>.yaml` | 0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1 | 0.1 | 8 | 50.93M |
| Fine | `qwen3_51m_muonc_matrix_wd_<matrix>_fallback_wd_<fallback>.yaml` | 0.1, 0.2, 0.5 | 0.05, 0.1, 0.2 | 9 | 50.93M |

All runs train dense Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer, a 1% validation split, and seed 42. The model uses eight layers, GQA with eight query heads and four KV heads, QK normalization, and attention sinks.

- MuonC uses momentum 0.99, Nesterov updates, `match_rms_adamw`, and ε = 1e-8. AdamW uses β₁ = 0.9, β₂ = 0.99, and ε = 1e-8.
- Each update processes 16 sequences × 16 accumulation steps × 1,024 tokens. Each run trains for 50,000 updates (13.1072B tokens) with bf16, whole-model compilation, and gradient clipping at 1.0.
- The learning rate warms up to `1e-2` over 1,500 steps and follows a cosine schedule down to `1e-5`.
- Training logs every 10 steps, evaluates on 100 batches every 100 steps, and saves a checkpoint every 5,000 steps.

## Run

Run from the repository root. Check `nvidia-smi` and replace GPU 0 with a free device if needed.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/muonc_weight_decay/run_fine.sh > logs/muonc_weight_decay_fine.log 2>&1 &
```

To run the original eight configurations separately, use the coarse launcher.

```bash
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/muonc_weight_decay/run_coarse.sh > logs/muonc_weight_decay_coarse.log 2>&1 &
```

Each launcher runs its configurations sequentially and forwards CLI arguments to every run. Append `--training.early_stop=10000` after the script name for a 10,000-step screen that retains the 50,000-step schedule.

Each config has its own directory under `checkpoints/muonc_weight_decay/` and a distinct run name in the W&B project `pretrain-muonc-weight-decay`.

## Results

| Sweep | Matrix decay | Fallback decay | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---:|---:|---|
| Coarse | 0 | 0.1 | — | — | Pending |
| Coarse | 0.01 | 0.1 | — | — | Pending |
| Coarse | 0.02 | 0.1 | — | — | Pending |
| Coarse | 0.05 | 0.1 | — | — | Pending |
| Coarse | 0.1 | 0.1 | — | — | Pending |
| Coarse | 0.2 | 0.1 | — | — | Pending |
| Coarse | 0.5 | 0.1 | — | — | Pending |
| Coarse | 1 | 0.1 | — | — | Pending |
| Fine | 0.1 | 0.05 | — | — | Pending |
| Fine | 0.1 | 0.1 | — | — | Pending |
| Fine | 0.1 | 0.2 | — | — | Pending |
| Fine | 0.2 | 0.05 | — | — | Pending |
| Fine | 0.2 | 0.1 | — | — | Pending |
| Fine | 0.2 | 0.2 | — | — | Pending |
| Fine | 0.5 | 0.05 | — | — | Pending |
| Fine | 0.5 | 0.1 | — | — | Pending |
| Fine | 0.5 | 0.2 | — | — | Pending |

## Notes

- MuonC scales matrix decay by `lr / max_lr`. AdamW applies standard decay to the tied embedding weights. Parameters in no-decay groups remain exempt.
- The fine runs with fallback decay 0.1 repeat the corresponding coarse settings. Compare validation loss and bits per byte (BPB) at equal token counts.
