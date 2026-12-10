# Muon vs AdamW

Compare hybrid Muon with AdamW on Qwen3 51M / OpenWebText using the same model, data, and training schedule.

## Hypothesis

Muon orthogonalizes the momentum update of each 2D hidden weight with Newton–Schulz, giving every matrix direction a comparable step. This should converge faster than AdamW's per-coordinate normalization. This sweep measures the peak learning rate that gives Muon the best validation loss.

## Setup

`CompositeOptimizer` routes 2D hidden matrices, including attention and MLP projections, through Muon. It routes embeddings, output head, and RMSNorm scales through AdamW. The runs share the model, OpenWebText data, and schedule. The AdamW baseline stays at `lr=1e-2`. The Muon runs vary the shared `optimizer.lr`, which applies to both Muon and fallback AdamW parameter groups.

| Config | Optimizer | Params | Muon-routed | LR → min_lr | WD | Effective batch |
|---|---|---:|---:|---|---:|---:|
| qwen3_51m_adamw | AdamW | 50.93M | — | 1e-2 → 1e-5 | 0.1 | 256 |
| qwen3_51m_muon_lr2e-3 | Hybrid Muon | 50.93M | 25.17M (49%) | 2e-3 → 1e-5 | 0.1 | 256 |
| qwen3_51m_muon_lr5e-3 | Hybrid Muon | 50.93M | 25.17M (49%) | 5e-3 → 1e-5 | 0.1 | 256 |
| qwen3_51m_muon_lr1e-2 | Hybrid Muon | 50.93M | 25.17M (49%) | 1e-2 → 1e-5 | 0.1 | 256 |
| qwen3_51m_muon_lr2e-2 | Hybrid Muon | 50.93M | 25.17M (49%) | 2e-2 → 1e-5 | 0.1 | 256 |

- Seq length is 1024. Batch size is 16 with 16 gradient accumulation steps. Each run has 50K steps in bf16 with attention sinks enabled and a cosine schedule with 1500 warmup steps.
- Muon momentum is 0.99. AdamW β2 is 0.99. Logging occurs every 10 steps.
- `eval_every=100`, `eval_steps=100`, and `checkpoint_every=5000`.
- W&B project: `pretrain-muon`. Each run writes to a checkpoint directory and W&B run named after its config.

## Run

```bash
nohup bash experiments/muon/run.sh > logs/muon.log 2>&1 &
```

## Results

| Config | Peak LR | Val loss | Δ vs AdamW |
|---|---:|---:|---:|
| qwen3_51m_adamw | 1e-2 | TBD | — |
| qwen3_51m_muon_lr2e-3 | 2e-3 | TBD | TBD |
| qwen3_51m_muon_lr5e-3 | 5e-3 | TBD | TBD |
| qwen3_51m_muon_lr1e-2 | 1e-2 | TBD | TBD |
| qwen3_51m_muon_lr2e-2 | 2e-2 | TBD | TBD |

## Notes

- Muon keeps a momentum buffer for each routed 2D parameter. AdamW-routed parameters keep `exp_avg` and `exp_avg_sq`.
- `optim/momentum_norm` and `optim/variance_norm` read `exp_avg` and `exp_avg_sq` in `src/metrics/functional.py`, so they cover only AdamW-routed parameters in the hybrid run.
