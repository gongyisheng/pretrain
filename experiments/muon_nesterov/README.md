# Muon Nesterov Comparison

## Hypothesis

Nesterov momentum may improve Muon validation loss and BPB relative to ordinary momentum under otherwise identical training settings.

## Setup

| Config | Nesterov | Approx. parameters |
|---|---:|---:|
| `qwen3_51m_muon_nesterov_off` | Off | 50.93M |
| `qwen3_51m_muon_nesterov_on` | On | 50.93M |

The parameter count is 50,931,264, computed with `TransformerLM.compute_parameters`. Both runs use dense Qwen3 51M, OpenWebText, the custom 50K BPE tokenizer, a 1% validation split, and seed 42.

The hybrid `muonadam` optimizer uses Muon for hidden matrices and AdamW for remaining parameters. Muon uses weight decay `0.2`, momentum `0.99`, `match_rms_adamw` learning-rate adjustment, and ε `1e-8`; only Nesterov differs. AdamW uses weight decay `0.1`, β₁/β₂ `(0.9, 0.99)`, and ε `1e-8`.

Training uses sequence length 1024, effective batch size 256 (batch size 16 × accumulation 16), 50,000 steps, 13.1072B tokens, bf16, gradient clipping 1.0, and a cosine schedule from `1e-2` to `1e-5` with 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches; checkpoints save every 5,000 steps.

## Run

The runner executes both settings sequentially and forwards CLI arguments. Checkpoints go under `checkpoints/muon_nesterov/<config stem>/`; W&B uses project `pretrain-muon-nesterov` and run names `qwen3-51m-muon-nesterov-{off,on}`.

Check GPU usage, then choose a free device:

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 bash experiments/muon_nesterov/run.sh
```

For a 10k-step screen that preserves the 50k-step cosine schedule:

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/muon_nesterov/run.sh --training.early_stop=10000
```

Run an individual configuration directly:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train.py \
  --config experiments/muon_nesterov/qwen3_51m_muon_nesterov_on.yaml
```

## Results

| Nesterov | Final validation loss | Final validation BPB | Status |
|---|---:|---:|---|
| Off | — | — | Pending |
| On | — | — | Pending |

## Notes

- Compare both runs at equal token counts.
- This is a single-seed comparison; repeat promising results with additional seeds.
- Muon weight decay is `0.2`; the AdamW companion weight decay is `0.1`.
