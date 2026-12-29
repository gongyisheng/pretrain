# MuonH Initialization Sweep

## Hypothesis

MuonH preserves the initial Frobenius norms of the hidden matrices it updates. Scaling the initial weights by layer dimensions may improve early training stability and reduce validation loss compared with using a fixed standard deviation.

## Setup

Both sweeps use normal initialization on Qwen3 51M. The first sweep uses seed 42 for the nine settings from the [AdamW initialization sweep](../adamw_init_method/run.sh) and three larger fixed standard deviations.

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

The seed sweep tests whether the ranking holds across three randomly selected seeds. For each seed (`9947`, `9058`, then `1157`), it runs the four configs below in order, for 12 additional runs.

| Config | Method | `init_std` | Approx. parameters |
|---|---|---:|---:|
| `qwen3_51m_muonh_seed_{seed}_lecun.yaml` | LeCun | 0.02 | 50.93M |
| `qwen3_51m_muonh_seed_{seed}_xavier.yaml` | Xavier | 0.02 | 50.93M |
| `qwen3_51m_muonh_seed_{seed}_fixed_std_0.05.yaml` | Fixed | 0.05 | 50.93M |
| `qwen3_51m_muonh_seed_{seed}_kaiming.yaml` | Kaiming | 0.02 | 50.93M |

MuonH uses Nesterov momentum `0.99`, zero weight decay, `muon_eps: 1e-6` and `hyperball_eps: 1e-6`. The AdamW fallback uses betas `(0.9, 0.99)`, weight decay `0.05` on the tied embedding and `adam_eps: 1e-8`.

Each run trains on OpenWebText with sequence length 1024, batch size 16, 16 gradient accumulation steps, bf16 and gradient clipping at 1.0. The learning rate warms up to `5e-3` over 1,500 steps and follows a cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, use `nvidia-smi` to select a free GPU. The examples use GPU 0.

```bash
# Initialization sweep with seed 42
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_init_method/run.sh

# Optional 10,000-step screening run with the same learning-rate schedule
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_init_method/run.sh --training.early_stop=10000

# Three seeds, four methods per seed
mkdir -p logs
CUDA_VISIBLE_DEVICES=0 nohup bash experiments/muonh_init_method/run_seed.sh > logs/muonh_init_method_seed.log 2>&1 &
```

Both launchers run sequentially and forward CLI overrides to every run. Each filename stem identifies a checkpoint directory under `checkpoints/muonh_init_method/` and a W&B run in `pretrain-muonh-init-method`.

## Results

### Initialization sweep with seed 42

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

### Seed sweep

Validation loss at 50,000 steps, with the mean and sample standard deviation across the three seeds.

| Method | Seed 9947 | Seed 9058 | Seed 1157 | Mean ± SD |
|---|---:|---:|---:|---:|
| LeCun | — | — | — | — |
| Xavier | — | — | — | — |
| Fixed 0.05 | — | — | — | — |
| Kaiming | — | — | — | — |

## Notes

Fixed initialization uses the specified standard deviation for both the projection weights and the tied embedding. In the seed sweep, the fixed run therefore uses 0.05 for the tied embedding. LeCun, Xavier and Kaiming use 0.02 for the tied embedding and differ in how they initialize the attention and MLP projections.

Compare training loss and gradient norms during warmup, then validation loss and bits per byte (BPB) at matched steps.
