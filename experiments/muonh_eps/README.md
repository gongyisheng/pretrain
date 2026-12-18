# MuonH epsilon sweeps

## Hypothesis

MuonH validation loss may be more sensitive to epsilon during Newton–Schulz normalization than during Hyperball direction normalization and projection. Each sweep varies one epsilon to isolate its effect.

## Setup

The Muon sweep fixes `hyperball_eps` at `1e-10`. The Hyperball sweep fixes `muon_eps` at `1e-8`.

| Swept ε | Muon sweep config | Hyperball sweep config | Approx. parameters |
|---:|---|---|---:|
| `1e-3` | `qwen3_51m_muonh_muon_eps_1e-3.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-3.yaml` | 50.93M |
| `1e-6` | `qwen3_51m_muonh_muon_eps_1e-6.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-6.yaml` | 50.93M |
| `1e-8` | `qwen3_51m_muonh_muon_eps_1e-8.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-8.yaml` | 50.93M |
| `1e-10` | `qwen3_51m_muonh_muon_eps_1e-10.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-10.yaml` | 50.93M |
| `1e-12` | `qwen3_51m_muonh_muon_eps_1e-12.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-12.yaml` | 50.93M |
| `1e-15` | `qwen3_51m_muonh_muon_eps_1e-15.yaml` | `qwen3_51m_muonh_hyperball_eps_1e-15.yaml` | 50.93M |

Each sweep includes its own control with Muon ε `1e-8` and Hyperball ε `1e-10`. Both controls match the [MuonH run with AdamW betas `(0.9, 0.999)`](../muonh_b1_b2/qwen3_51m_muonh_b1_0.9_b2_0.999.yaml). All runs use these betas with AdamW epsilon `1e-8` and weight decay `0.05`. MuonH uses Nesterov momentum `0.99` and zero weight decay.

Each run trains Qwen3 51M on OpenWebText for 50,000 steps with seed 42, bf16, sequence length 1024, batch size 16 and 16 gradient accumulation steps. The learning rate warms up to `5e-3` over 1,500 steps, then follows a cosine decay to `1e-5`.

## Run

From the repository root, use `nvidia-smi` to select a free GPU. The examples use GPU 0.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_eps/run_muon_eps.sh
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_eps/run_hyperball_eps.sh
```

Each launcher runs six configs in table order and forwards CLI overrides. All 12 runs have distinct checkpoint directories under `checkpoints/muonh_eps/` and run names in the W&B project `pretrain-muonh-eps`.

## Results

| Swept ε | Muon sweep loss | Muon sweep BPB | Hyperball sweep loss | Hyperball sweep BPB |
|---:|---:|---:|---:|---:|
| `1e-3` | — | — | — | — |
| `1e-6` | — | — | — | — |
| `1e-8` | — | — | — | — |
| `1e-10` | — | — | — | — |
| `1e-12` | — | — | — | — |
| `1e-15` | — | — | — | — |

## Notes

Compare validation loss and bits per byte (BPB) against each sweep's control at equal token counts. These metrics report the fraction of positive norms below the corresponding epsilon before clamping.

- `optim/muon_eps_bound_ratio` measures update matrix norms before Newton–Schulz iteration.
- `optim/hyperball_direction_eps_bound_ratio` measures direction norms before normalization.
- `optim/hyperball_projection_eps_bound_ratio` measures updated weight norms before projection.
