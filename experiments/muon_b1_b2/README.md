# Muon β₁/β₂ Sweep for the AdamW Fallback

## Hypothesis

Tuning the AdamW fallback betas may reduce validation loss and bits per byte (BPB) relative to the `(0.9, 0.99)` control.

## Setup

| Config pattern | AdamW β₁ | AdamW β₂ | Runs | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_muon_b1_{b1}_b2_{b2}.yaml` | 0.9, 0.95, 0.99 | 0.95, 0.99, 0.999 | 9 | 50.93M |

Muon (`muonw`) updates the hidden matrices with momentum `0.99`, Nesterov enabled, `match_rms_adamw` learning-rate scaling, and weight decay `0.1`. AdamW updates the shared embedding and LM head weight, normalization parameters, and attention sinks, applying weight decay `0.05` to the shared weight. Both optimizers use epsilon `1e-8`. The control matches the [Muon weight decay sweep config with matrix decay 0.1 and fallback decay 0.05](../muon_weight_decay/qwen3_51m_muon_matrix_wd_0.1_fallback_wd_0.05.yaml).

All runs use Qwen3 51M on OpenWebText with the custom 50K BPE tokenizer, a 1% validation split, and seed 42. Training uses bf16, sequence length 1024, batch size 16, 16 gradient accumulation steps, and gradient clipping at 1.0. The learning rate warms up to `1e-2` over 1,500 steps and decays to `1e-5` on a cosine schedule ending at step 50,000. Each run evaluates 100 batches every 100 steps and saves checkpoints every 5,000 steps.

## Run

From the repository root, use `nvidia-smi` to find a free GPU and replace `0` with its index.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muon_b1_b2/run.sh
```

The launcher runs all nine configs sequentially and forwards CLI overrides to every run. Each config has a checkpoint directory under `checkpoints/muon_b1_b2/` and a unique run name in the `pretrain-muon-b1-b2` W&B project.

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

Compare validation loss and BPB at equal token counts. Pass `--training.early_stop=10000` to screen the pairs for 10,000 steps while preserving the full cosine schedule.
