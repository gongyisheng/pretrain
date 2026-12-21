# MuonC β₁/β₂ Sweep for the AdamW Fallback

## Hypothesis

Tuning the AdamW fallback betas may reduce validation loss and bits per byte (BPB) relative to the `(0.9, 0.99)` control.

## Setup

| Config pattern | AdamW β₁ | AdamW β₂ | Runs | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_muonc_b1_{b1}_b2_{b2}.yaml` | 0.9, 0.95, 0.99 | 0.95, 0.99, 0.999 | 9 | 50.93M |

MuonC updates the hidden matrices with momentum `0.99`, Nesterov enabled, `match_rms_adamw` learning-rate scaling, and weight decay coefficient `0.2` scaled by the current learning rate divided by its peak. AdamW applies weight decay `0.05` to the shared embedding and LM head weight. Normalization parameters and attention sinks use zero decay. The control matches the [MuonC momentum-0.99 config](../muonc_momentum/qwen3_51m_muonc_momentum_0.99.yaml).

All runs train Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer, LeCun initialization, seed 42, and bf16. Training uses sequence length 1024, batch size 16, and 16 gradient accumulation steps. The learning rate warms up to `1e-2` over 1,500 steps and decays to `1e-5` on a cosine schedule ending at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

From the repository root, use `nvidia-smi` to find a free GPU and replace `0` with its index.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_b1_b2/run.sh
```

The launcher runs all nine configs sequentially and forwards CLI overrides to each run. Each config has its own directory under `checkpoints/muonc_b1_b2/` and a unique run name in the W&B project `pretrain-muonc-b1-b2`.

## Results

| AdamW β₁ | AdamW β₂ | Final validation loss | Final validation BPB | Status |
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

Compare validation loss and BPB at equal token counts. To isolate the effect of each beta, hold the other beta fixed.
