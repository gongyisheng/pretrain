# d_model × depth

Test whether allocating a fixed activated non-embedding budget to `d_model` or depth improves validation loss. Here **depth** means `n_layers`; MLP intermediate width stays at `3*d_model`.

## Setup

All configs derive from `configs/qwen3_51m.yaml`, retaining head dimension 64, query/KV ratio two, QK normalization, attention sinks, RoPE, tied embeddings, sequence length 1024, and seed 42. Each architecture sweeps peak learning rates `1e-3`, `2e-3`, `5e-3`, `1e-2`, `2e-2`, and `5e-2`.

The matched budget is **activated non-embedding parameters**, `TransformerLM.compute_parameters(...)["active_non_emb"]`. It excludes the tied token/output embedding matrix, counted once in total parameters. These dense models activate every non-embedding parameter, so `non_emb = active_non_emb`; total parameters intentionally vary with `d_model`.

The common anchor is `d_model=1024`, eight layers, and MLP intermediate width 3072, with **100,681,856 active non-embedding parameters**. Both experiments use exactly this anchor architecture.

Depths are solved against the anchor budget and rounded to whole layers. Maximum absolute active non-embedding deviation is 0.0637%.

| Config | `d_model` | Layers | MLP width | Heads / KV | `active_non_emb` | Total parameters | Forward FLOPs/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [qwen3_114m_a101m_d256_lr1e-3.yaml](qwen3_114m_a101m_d256_lr1e-3.yaml) | 256 | 128 | 768 | 4 / 2 | 100,745,984 (100.746M) | 113,623,808 (113.624M) | 361,620,736 |
| [qwen3_126m_a101m_d512_lr1e-3.yaml](qwen3_126m_a101m_d512_lr1e-3.yaml) | 512 | 32 | 1,536 | 8 / 4 | 100,700,928 (100.701M) | 126,456,576 (126.457M) | 320,072,192 |
| [qwen3_152m_a101m_d1024_lr1e-3.yaml](qwen3_152m_a101m_d1024_lr1e-3.yaml) | 1024 | 8 | 3,072 | 16 / 8 | 100,681,856 (100.682M) | 152,193,152 (152.193M) | 337,896,448 |

For `d = d_model`, `m = mlp.intermediate_size`, and `L = n_layers`:

```text
active_non_emb = L*(3*d^2 + 3*d*m + 2*d + 128 + d/64) + d
P_total = active_non_emb + 50304*d
```

Per-layer terms count GQA projections, SwiGLU projections, two RMSNorms, QK norms, and attention sinks; the final `d` counts the output RMSNorm. The padded vocabulary has 50,304 entries.

Counts and forward FLOPs come from `TransformerLM.compute_parameters` and `TransformerLM.compute_flops` at sequence length 1024. Counts also match construction on meta tensors. FLOPs follow the repository's analytic convention, including its unpadded vocabulary for the output projection; they estimate forward cost, not measured training cost.

Training uses batch size 16, 16 gradient accumulation steps, 50,000 optimizer steps, and bf16. MuonAdam uses MuonH (hyperball) for selected hidden matrices and AdamW for the remaining parameters. MuonH uses momentum `0.95`, zero weight decay, and no shape-based LR adjustment. The cosine schedule warms up for 1,500 steps and decays to `1e-5`. Checkpoints save every 5,000 steps, and evaluation runs every 100 steps for 100 batches.

Config stems use `qwen3_<total>m_a101m_d<d_model>_lr<lr>`. The first count is rounded total parameters (114M, 126M, or 152M) and `a101m` is rounded activated non-embedding parameters. Exact counts appear above.

## Run

From the repository root, choose a free GPU after checking `nvidia-smi`:

```bash
CUDA_VISIBLE_DEVICES=<free-device> bash experiments/d_model_x_depth/run.sh
```

The launcher runs all 18 configs sequentially, sweeping the six learning rates for each architecture. It forwards additional training arguments and stops on failure. Checkpoints use `checkpoints/d_model_x_depth/<config stem>/`. Runs appear in the W&B project `pretrain-d-model-x-depth` with names `qwen3-<total>m-a101m-d<d_model>-lr<lr>`.

## Results

| `d_model` | Peak LR | Validation loss | Tokens/second | Peak GPU memory | Status |
| ---: | ---: | ---: | ---: | ---: | --- |
| 256 | 1e-3 | Pending | Pending | Pending | Not run |
| 256 | 2e-3 | Pending | Pending | Pending | Not run |
| 256 | 5e-3 | Pending | Pending | Pending | Not run |
| 256 | 1e-2 | Pending | Pending | Pending | Not run |
| 256 | 2e-2 | Pending | Pending | Pending | Not run |
| 256 | 5e-2 | Pending | Pending | Pending | Not run |
| 512 | 1e-3 | Pending | Pending | Pending | Not run |
| 512 | 2e-3 | Pending | Pending | Pending | Not run |
| 512 | 5e-3 | Pending | Pending | Pending | Not run |
| 512 | 1e-2 | Pending | Pending | Pending | Not run |
| 512 | 2e-2 | Pending | Pending | Pending | Not run |
| 512 | 5e-2 | Pending | Pending | Pending | Not run |
| 1024 | 1e-3 | Pending | Pending | Pending | Not run |
| 1024 | 2e-3 | Pending | Pending | Pending | Not run |
| 1024 | 5e-3 | Pending | Pending | Pending | Not run |
| 1024 | 1e-2 | Pending | Pending | Pending | Not run |
| 1024 | 2e-2 | Pending | Pending | Pending | Not run |
| 1024 | 5e-2 | Pending | Pending | Pending | Not run |

## Notes

Matching active non-embedding parameters does not fix total parameters, compute, or memory. The embedding matrix grows with `d_model`; attention and activation costs also vary. Batch size and accumulation stay fixed. The 128-layer model adds substantial sequential execution and activation storage; equal parameter counts do not imply equal throughput. Measure peak memory and throughput alongside loss. No training has been launched.
