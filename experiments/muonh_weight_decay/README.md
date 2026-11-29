# MuonH Weight-Decay Sweep

## Hypothesis

Changing AdamW weight decay on the shared token embedding and language-model
head may improve validation loss and bits per byte at equal training steps.

## Setup

All runs use the Qwen3-51M model from the MuonH learning-rate sweep, OpenWebText,
sequence length 1024, and seed 42. The cosine schedule runs for 50,000 steps,
with 1,500 warmup steps, a peak LR of `5e-3`, and a minimum LR of `1e-5`.
MuonH uses momentum `0.99`, Nesterov updates, `adjust_lr_fn: null`, and zero
weight decay. AdamW uses betas `(0.9, 0.99)`.

| Config | AdamW weight decay | MuonH weight decay | Approx. parameters |
|---|---:|---:|---:|
| `qwen3_51m_muonh_wd_0` | 0 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.01` | 0.01 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.02` | 0.02 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.05` | 0.05 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.1` | 0.1 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.2` | 0.2 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_0.5` | 0.5 | 0 | 50.93M |
| `qwen3_51m_muonh_wd_1` | 1 | 0 | 50.93M |

Training uses batch size 16 and 16 gradient accumulation steps. Checkpoints
are saved every 5,000 steps and evaluation uses 100 batches every 100 steps.

## Run

Check GPU usage from the repository root and set `gpu` to a free device index.

```bash
nvidia-smi
gpu=0
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/muonh_weight_decay/run.sh
```

To stop at 10,000 steps while keeping the 50,000-step cosine schedule, pass an
override to the sweep launcher.

```bash
CUDA_VISIBLE_DEVICES="$gpu" bash experiments/muonh_weight_decay/run.sh --training.early_stop=10000
```

## Results

| AdamW weight decay | Validation loss | Validation BPB | Status |
|---|---:|---:|---|
| 0 | — | — | Pending |
| 0.01 | — | — | Pending |
| 0.02 | — | — | Pending |
| 0.05 | — | — | Pending |
| 0.1 | — | — | Pending |
| 0.2 | — | — | Pending |
| 0.5 | — | — | Pending |
| 1 | — | — | Pending |

## Notes

- AdamW applies the swept decay to the single weight shared by the token
  embedding and `lm_head`. Norms, biases, and attention sinks belong to
  AdamW's zero-decay group. MuonH updates the hidden matrices.
- AdamW decay `0.1` matches the source MuonH configuration.
- Each run writes to `checkpoints/muonh_weight_decay/<config>/` and uses a
  distinct run name in W&B project `pretrain-muonh-weight-decay`.
