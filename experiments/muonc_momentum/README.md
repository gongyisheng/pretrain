# MuonC Momentum Sweep

## Hypothesis

MuonC momentum may improve validation loss and BPB relative to the reference value of `0.95` when varied across `0.8`, `0.9`, `0.95`, `0.99`, and `0.999`.

## Setup

| Config | MuonC momentum | Approx. parameters |
|---|---:|---:|
| `qwen3_51m_muonc_momentum_0.8` | 0.8 | 50.93M |
| `qwen3_51m_muonc_momentum_0.9` | 0.9 | 50.93M |
| `qwen3_51m_muonc_momentum_0.95` | 0.95 | 50.93M |
| `qwen3_51m_muonc_momentum_0.99` | 0.99 | 50.93M |
| `qwen3_51m_muonc_momentum_0.999` | 0.999 | 50.93M |

The parameter count is 50,931,264, computed with `TransformerLM.compute_parameters`. All runs use the dense Qwen3 51M model from `configs/qwen3_51m.yaml`, OpenWebText, the custom 50K BPE tokenizer, and a 1% validation split. Model initialization uses seed 42 for every run.

The hybrid `muonadam` optimizer uses MuonC for hidden matrices and AdamW for the remaining parameters. MuonC uses the listed momentum, Nesterov updates, ε `1e-8`, `match_rms_adamw` learning-rate adjustment, and corrected weight decay with coefficient `0.1`. AdamW uses fixed β₁/β₂ `(0.9, 0.99)`, ε `1e-8`, and weight decay `0.1`.

Training uses sequence length 1024, effective batch size 256 (batch size 16 × accumulation 16), 50,000 steps, 13.1072B tokens, bf16, gradient clipping 1.0, and a cosine schedule from `5e-4` to `5e-5` with 1,500 warmup steps. Evaluation runs every 100 steps for 100 batches. Checkpoints are saved every 5,000 steps.

## Run

The runner executes all five momenta sequentially and forwards CLI arguments to each run. Checkpoints go under `checkpoints/muonc_momentum/<config stem>/`. W&B uses project `pretrain-muonc-momentum` and run names `qwen3-51m-muonc-momentum-<value>`.

Check GPU usage and set `gpu_index` to a free device. The example uses device 0.

```bash
nvidia-smi
gpu_index=0
CUDA_VISIBLE_DEVICES="$gpu_index" bash experiments/muonc_momentum/run.sh
```

Use `--training.early_stop=10000` for a 10k-step screen that keeps the 50k-step cosine schedule.

```bash
CUDA_VISIBLE_DEVICES="$gpu_index" bash experiments/muonc_momentum/run.sh --training.early_stop=10000
```

Pass one YAML file to run an individual configuration.

```bash
CUDA_VISIBLE_DEVICES="$gpu_index" uv run python scripts/train.py \
  --config experiments/muonc_momentum/qwen3_51m_muonc_momentum_0.95.yaml
```

## Results

| MuonC momentum | Final validation loss | Final validation BPB | Status |
|---:|---:|---:|---|
| 0.8 | — | — | Pending |
| 0.9 | — | — | Pending |
| 0.95 | — | — | Pending |
| 0.99 | — | — | Pending |
| 0.999 | — | — | Pending |

## Notes

- Compare validation loss and BPB at equal token counts.
- A screening run stops at 10k optimizer steps while retaining the original 50k-step scheduler, so its learning-rate trajectory matches the prefix of a full run.
- Retrain selected finalists from scratch to 50k steps for the final comparison.
- The selected momentum is conditional on the fixed AdamW companion betas and other optimizer settings.
