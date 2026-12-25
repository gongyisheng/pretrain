# MuonH Initialization Sweep

## Hypothesis

MuonH preserves the initial Frobenius norms of the hidden matrices it updates. Scaling the initial weights by layer dimensions may improve early training stability and reduce validation loss compared with using a fixed standard deviation.

## Setup

All twelve runs use normal initialization on Qwen3 51M. The sweep includes the nine settings from the [AdamW initialization sweep](../adamw_init_method/run.sh) and three larger fixed standard deviations.

| Config | Method | `init_std` | Approx. parameters |
|---|---|---:|---:|
| `qwen3_51m_muonh_fixed_std_0.001.yaml` | Fixed | 0.001 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.002.yaml` | Fixed | 0.002 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.005.yaml` | Fixed | 0.005 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.01.yaml` | Fixed | 0.01 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.02.yaml` | Fixed | 0.02 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.05.yaml` | Fixed | 0.05 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.1.yaml` | Fixed | 0.1 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.2.yaml` | Fixed | 0.2 | 50.93M |
| `qwen3_51m_muonh_fixed_std_0.5.yaml` | Fixed | 0.5 | 50.93M |
| `qwen3_51m_muonh_lecun.yaml` | LeCun | 0.02 | 50.93M |
| `qwen3_51m_muonh_xavier.yaml` | Xavier | 0.02 | 50.93M |
| `qwen3_51m_muonh_kaiming.yaml` | Kaiming | 0.02 | 50.93M |

MuonH uses Nesterov momentum `0.99`, zero weight decay, `muon_eps: 1e-6` and `hyperball_eps: 1e-6`. The AdamW fallback uses betas `(0.9, 0.999)`, weight decay `0.05` on the tied embedding and `adam_eps: 1e-8`.

Each run trains on OpenWebText with seed 42, sequence length 1024, batch size 16, 16 gradient accumulation steps, bf16 and gradient clipping at 1.0. The learning rate warms up to `5e-3` over 1,500 steps and follows a cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, use `nvidia-smi` to select a free GPU. The examples use GPU 0.

```bash
# Full sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_init_method/run.sh

# Optional 10,000-step screening run with the same learning-rate schedule
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_init_method/run.sh --training.early_stop=10000
```

The launcher runs the configs in table order and forwards CLI overrides to every run. Each filename stem identifies a checkpoint directory under `checkpoints/muonh_init_method/` and a W&B run in `pretrain-muonh-init-method`.

## Results

| Method | `init_std` | Validation loss at 10k | Validation loss at 50k | BPB at 50k |
|---|---:|---:|---:|---:|
| Fixed | 0.001 | — | — | — |
| Fixed | 0.002 | — | — | — |
| Fixed | 0.005 | — | — | — |
| Fixed | 0.01 | — | — | — |
| Fixed | 0.02 | — | — | — |
| Fixed | 0.05 | — | — | — |
| Fixed | 0.1 | — | — | — |
| Fixed | 0.2 | — | — | — |
| Fixed | 0.5 | — | — | — |
| LeCun | 0.02 | — | — | — |
| Xavier | 0.02 | — | — | — |
| Kaiming | 0.02 | — | — | — |

## Notes

Fixed initialization changes both the projection weights and the tied embedding. The fixed 0.02, LeCun, Xavier and Kaiming runs all use a standard deviation of 0.02 for the tied embedding. These four runs differ in how they initialize the attention and MLP projections.

Compare training loss and gradient norms during warmup, then validation loss and bits per byte (BPB) at matched steps.
