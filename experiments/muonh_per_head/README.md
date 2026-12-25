# MuonH Per-Head Sweep

## Hypothesis

Keeping each query and key head at its initial Frobenius norm may lower validation loss with MuonH. The third run tests whether applying the same constraint to each value head helps further.

## Setup

| Config | `qk_per_head` | `v_per_head` | Q/K/V radii per layer | Approx. parameters |
|---|---|---|---:|---:|
| `qwen3_51m_muonh_no_per_head` | false | false | 3 | 50.93M |
| `qwen3_51m_muonh_qk_per_head` | true | false | 13 | 50.93M |
| `qwen3_51m_muonh_qkv_per_head` | true | true | 16 | 50.93M |

Each of the eight Qwen3 layers has eight query heads, four key heads and four value heads. MuonH orthogonalizes updates and preserves the initial norm separately for each enabled 64 × 512 head. Each unsplit projection has one radius for the whole matrix.

The runs use the [MuonH epsilon sweep baseline](../muonh_eps/qwen3_51m_muonh_adam_eps_1e-8.yaml). MuonH uses Nesterov momentum `0.99`, zero matrix weight decay and `1e-6` for both `muon_eps` and `hyperball_eps`. The AdamW fallback uses betas `(0.9, 0.999)`, weight decay `0.05` and epsilon `1e-8`.

Training uses OpenWebText, LeCun normal initialization for hidden weights, seed 42, bf16, sequence length 1024, batch size 16 and 16 accumulation steps. The learning rate warms up to `5e-3` over 1,500 steps and follows cosine decay to `1e-5` at step 50,000. Each run evaluates 100 batches every 100 steps and saves a checkpoint every 5,000 steps.

## Run

From the repository root, select a free GPU. This example uses GPU 0.

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muonh_per_head/run.sh
```

The launcher runs the configs in table order and forwards CLI overrides to each run. Checkpoints go under `checkpoints/muonh_per_head/<config>/`. The W&B project is `pretrain-muonh-per-head`.

## Results

| Per-head projections | Final validation loss | Final validation BPB |
|---|---:|---:|
| None | Pending | Pending |
| Q/K | Pending | Pending |
| Q/K/V | Pending | Pending |

## Notes

Compare `val/loss` and `val/bpb` at equal steps. Splitting a projection changes both the orthogonalization and the norm constraint, so the sweep measures their combined effect.
