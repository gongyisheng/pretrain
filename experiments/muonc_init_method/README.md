# MuonC Initialization Sweep

## Hypothesis

Scaling the initial projection weights by their input and output dimensions may improve training stability and reduce validation loss with MuonC. Fixed normal initialization with a standard deviation of 0.02 is the control.

## Setup

The nine runs use the same initialization settings as the [Muon sweep](../muon_init_method/README.md) on Qwen3 51M.

| Config stem | Method | `init_std` | Approx. parameters |
|---|---|---:|---:|
| `qwen3_51m_muonc_fixed_std_0.001` | Fixed | 0.001 | 50.93M |
| `qwen3_51m_muonc_fixed_std_0.002` | Fixed | 0.002 | 50.93M |
| `qwen3_51m_muonc_fixed_std_0.005` | Fixed | 0.005 | 50.93M |
| `qwen3_51m_muonc_fixed_std_0.01` | Fixed | 0.01 | 50.93M |
| `qwen3_51m_muonc_fixed_std_0.02` | Fixed | 0.02 | 50.93M |
| `qwen3_51m_muonc_fixed_std_0.05` | Fixed | 0.05 | 50.93M |
| `qwen3_51m_muonc_lecun` | LeCun | 0.02 | 50.93M |
| `qwen3_51m_muonc_xavier` | Xavier | 0.02 | 50.93M |
| `qwen3_51m_muonc_kaiming` | Kaiming | 0.02 | 50.93M |

The optimizer matches the [MuonC epsilon sweep baseline](../muonc_eps/qwen3_51m_muonc_muon_eps_1e-6_adam_eps_1e-8.yaml). MuonC updates attention and MLP projections with Nesterov momentum 0.99, corrected weight decay 0.2, `match_rms_adamw` and epsilon `1e-6`. The AdamW fallback uses betas `(0.9, 0.99)`, weight decay 0.05 on the tied embedding and epsilon `1e-8`.

Each run trains on OpenWebText with seed 42, sequence length 1,024, batch size 16, 16 gradient accumulation steps, bf16 and gradient clipping at 1.0. The learning rate warms up to `1e-2` over 1,500 steps and follows cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

Use `nvidia-smi` to select a free GPU. These examples use GPU 0. Run from the repository root.

```bash
# Full sweep
CUDA_VISIBLE_DEVICES=0 bash experiments/muonc_init_method/run.sh

# Control only
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/muonc_init_method/qwen3_51m_muonc_fixed_std_0.02.yaml
```

The launcher runs configs in table order and forwards CLI overrides to each run. Each config stem names a checkpoint directory under `checkpoints/muonc_init_method/` and a W&B run in `pretrain-muonc-init-method`.

## Results

| Method | `init_std` | Final validation loss | Final validation BPB |
|---|---:|---:|---:|
| Fixed | 0.001 | — | — |
| Fixed | 0.002 | — | — |
| Fixed | 0.005 | — | — |
| Fixed | 0.01 | — | — |
| Fixed (control) | 0.02 | — | — |
| Fixed | 0.05 | — | — |
| LeCun | 0.02 | — | — |
| Xavier | 0.02 | — | — |
| Kaiming | 0.02 | — | — |

## Notes

All runs draw weights from normal distributions. Fixed initialization varies the scale of both the projections and the tied embedding. LeCun, Xavier and Kaiming keep the embedding standard deviation at 0.02, so comparing them with the control isolates projection initialization.

Compare training loss and gradient norms during warmup, then validation loss and bits per byte (BPB) at matched steps.
