import statistics
import time

import torch
from tokenizers import Tokenizer

from src.metrics import functional as metric_utils
from src.metrics.activation import (
    reset_activation_stats,
    set_activation_monitoring_status,
)
from src.metrics.quant import (
    reset_quantization_stats,
    set_quantization_monitoring_status,
)
from src.training.optimizer import AdamHOptimizer, CompositeOptimizer, MuonHOptimizer
from src.utils.config import TrainConfig
from src.utils.tracking_utils import WandbLogger

# (config flag, reset, arm) for train-window monitors.
# Monitors are independently enabled; eval records activations only (see eval_begin).
_MONITORS = (
    ("log_activation_norms", reset_activation_stats, set_activation_monitoring_status),
    ("log_quant_metrics", reset_quantization_stats, set_quantization_monitoring_status),
)


class MetricsCollector:
    """Tracks and assembles training/eval metrics, then dispatches to W&B."""

    def __init__(
        self,
        config: TrainConfig,
        device: str,
        logger: WandbLogger,
    ):
        self.config = config
        self.device = device
        self.logger = logger

        self.is_moe = config.model.is_moe
        if self.is_moe:
            model = config.model
            self._moe_layer_indices = [
                i for i in range(model.n_layers) if model.resolve_mlp(i)[0] == "moe"
            ]
            moe_kwargs = [model.resolve_mlp(i)[1] for i in self._moe_layer_indices]
            self._aux_floor = sum(
                kw["aux_loss_coef"] * kw["n_routed_experts_per_token"]
                for kw in moe_kwargs
                if kw.get("aux_loss")
            )
            self._n_moe_layers = len(moe_kwargs)

        self._flops_per_token = metric_utils.compute_flops_per_token(config)
        self._gpu_peak_flops = metric_utils.estimate_gpu_peak_flops(device)
        self.tokens_per_step = (
            config.training.batch_size
            * config.training.gradient_accumulation_steps
            * config.max_seq_len
        )

        # Per-window counters (reset every log_every steps).
        self._grad_clip_steps = 0
        self._steps_since_log = 0
        self._tokens_since_log = 0
        self._skipped_steps = 0
        self.total_tokens = 0
        self._t_last_log = time.time()

        self._last_loss = 0.0
        self._last_grad_norm = 0.0
        self._loss_scale = 1.0
        self._last_aux_loss: float | None = None
        self._param_snapshot: list[torch.Tensor] | None = None
        self._eps_bound_ratios: dict[str, float] = {}
        self._effective_lr: dict[str, float] = {}
        self._angular_lr: dict[str, float] = {}
        self._scale_before = 1.0
        self._param_step_norm: float | None = None
        self._momentum_norm: float | None = None
        self._variance_norm: float | None = None

        # MoE
        self._moe_expert_load = None

        # Eval accumulators (initialized by eval_begin).
        self._eval_loss_sum = 0.0
        self._eval_aux_sum = 0.0
        self._eval_n_batches = 0
        self._eval_bpb_tokens = 0
        self._eval_bpb_bytes = 0
        self._eval_acc_correct = 0
        self._eval_acc_total = 0

    # ------------------------------------------------------------------
    # Model summary
    # ------------------------------------------------------------------

    def print_model_summary(self) -> None:
        """Print the one-line startup banner (param counts + device).

        MoE models report total params + active (k-expert) non-embedding params;
        dense models report total + non-embedding.
        """
        counts = metric_utils.count_parameters(self.config)
        model = self.config.model
        attn_label = "/".join(
            sorted({model.resolve_attn(i)[0] for i in range(model.n_layers)})
        )
        mlp_label = "/".join(
            sorted({model.resolve_mlp(i)[0] for i in range(model.n_layers)})
        )
        label = f"{attn_label}+{mlp_label}"
        if self.is_moe:
            msg = (
                f"Model: {label} | {counts['total'] / 1e6:.1f}M total params "
                f"({counts['active_non_emb'] / 1e6:.1f}M active non-embedding) "
                f"| device={self.device}"
            )
        else:
            msg = (
                f"Model: {label} | {counts['total'] / 1e6:.1f}M params "
                f"({counts['non_emb'] / 1e6:.1f}M non-embedding) | device={self.device}"
            )
        print(msg)

    def train_begin(self) -> None:
        """Reset the log-window timer/counter. Call at the top of train() so
        the first window's tokens/sec excludes construction (and resume) time.
        """
        self._t_last_log = time.time()
        self._tokens_since_log = 0
        self._eps_bound_ratios.clear()
        self._effective_lr.clear()
        self._angular_lr.clear()
        self._param_step_norm = None
        self._momentum_norm = None
        self._variance_norm = None
        self._moe_expert_load = None

    def snapshot_pre_step(
        self,
        model: torch.nn.Module,
        step: int,
        scaler: torch.amp.GradScaler,
        optimizer: CompositeOptimizer,
    ) -> None:
        logging = self.config.logging
        is_log_step = (step + 1) % logging.log_every == 0
        if isinstance(optimizer.matrix, (AdamHOptimizer, MuonHOptimizer)):
            optimizer.matrix.hyperball_norms = (
                {} if is_log_step and logging.log_optimizer_eps_bound_ratios else None
            )
        if is_log_step and (logging.log_optimizer_step_norms or logging.log_angular_lr):
            self._param_snapshot = metric_utils.snapshot_params(model)
        else:
            self._param_snapshot = None
        self._scale_before = scaler.get_scale()

    def train_step_begin(self, model: torch.nn.Module, step: int) -> None:
        """Open (or leave shut) the accumulation window the next step will fill."""
        logging = self.config.logging
        is_log_step = (step + 1) % logging.log_every == 0
        for flag, reset, set_status in _MONITORS:
            recording = getattr(logging, flag) and is_log_step
            if recording:
                reset(model)
            set_status(recording)

    def on_train_step(
        self,
        step: int,
        loss: float,
        grad_norm: float,
        model: torch.nn.Module,
        optimizer: CompositeOptimizer,
        scaler: torch.amp.GradScaler,
        aux_loss: torch.Tensor | None = None,
    ) -> None:
        """Record the completed step and cache optimizer diagnostics for logging."""
        self._last_loss = loss
        self._last_aux_loss = aux_loss.item() if aux_loss is not None else None
        self._last_grad_norm = grad_norm
        self._loss_scale = scaler.get_scale() if scaler.is_enabled() else 1.0
        if self.is_moe:
            self._moe_expert_load = [
                meta["expert_load"].clone() for meta in model.forward_meta()
            ]

        step_skipped = self._loss_scale < self._scale_before
        if step_skipped:
            self._skipped_steps += 1
        if grad_norm > self.config.training.grad_clip:
            self._grad_clip_steps += 1
        self._steps_since_log += 1
        self._tokens_since_log += self.tokens_per_step
        self.total_tokens += self.tokens_per_step

        logging = self.config.logging
        snapshot = self._param_snapshot
        self._param_snapshot = None
        self._param_step_norm = None
        self._momentum_norm = None
        self._variance_norm = None
        self._effective_lr.clear()
        self._angular_lr.clear()
        self._eps_bound_ratios.clear()

        log_step = not step_skipped and (step + 1) % logging.log_every == 0
        if not log_step:
            return
        if logging.log_optimizer_step_norms and snapshot is not None:
            self._param_step_norm = metric_utils.compute_param_step_norm(
                model, snapshot
            )
            self._momentum_norm = metric_utils.compute_momentum_norm(optimizer)
            self._variance_norm = metric_utils.compute_variance_norm(optimizer)
        if logging.log_optimizer_eps_bound_ratios:
            self._eps_bound_ratios = metric_utils.compute_eps_bound_ratios(optimizer)
        if logging.log_effective_lr:
            self._effective_lr = metric_utils.compute_effective_lr(optimizer)
        if logging.log_angular_lr and snapshot is not None:
            self._angular_lr = metric_utils.compute_angular_lr(model, snapshot)

    def log_train(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: CompositeOptimizer,
    ) -> dict[str, float] | None:
        """On a log-cadence step: assemble the train log_dict, dispatch it to
        the logger, reset window counters, and return the dict (for the pbar).
        Off cadence: return None and do nothing. LR is read from the
        optimizer's first param group.
        """
        if step % self.config.logging.log_every != 0:
            return None

        lr = optimizer.param_groups[0]["lr"]
        now = time.time()
        elapsed = now - self._t_last_log
        tokens_per_sec = self._tokens_since_log / elapsed if elapsed > 0 else 0.0
        step_time_ms = (
            elapsed / self.config.logging.log_every * 1000 if elapsed > 0 else 0.0
        )

        loss = self._last_loss
        d: dict[str, float] = {
            # train
            "train/loss": loss,
            "train/flops": self._flops_per_token * self.total_tokens,
            "train/total_tokens": self.total_tokens,
            # lr
            "lr/scheduled": lr,
            # optim
            "optim/grad_clip_ratio": self._grad_clip_steps
            / max(self._steps_since_log, 1),
            "optim/loss_scale": self._loss_scale,
            "optim/skipped_steps": self._skipped_steps,
            # perf
            "perf/tokens_per_sec": tokens_per_sec,
            "perf/step_time_ms": step_time_ms,
            # grad norm
            "grad/norm/total": self._last_grad_norm,
        }

        # MoE aux loss (cached as a float in on_train_step)
        if self.is_moe and self._last_aux_loss is not None:
            d["train/aux_loss"] = self._last_aux_loss - self._aux_floor

        if self.is_moe and self._moe_expert_load is not None:
            maxvio = metric_utils.compute_moe_maxvio(self._moe_expert_load)
            for idx, v in zip(self._moe_layer_indices, maxvio):
                d[f"train-moe/maxvio_batch/layer_{idx}"] = v
            d["train-moe/maxvio_batch/mean"] = statistics.mean(maxvio)
            d["train-moe/maxvio_batch/max"] = max(maxvio)
            unrouted = metric_utils.compute_moe_unrouted_expert_count(
                self._moe_expert_load
            )
            for idx, v in zip(self._moe_layer_indices, unrouted):
                d[f"train-moe/unrouted/layer_{idx}"] = v

        if self.config.task == "pretrain":
            d["train/perplexity"] = metric_utils.compute_perplexity(loss)

        # MFU
        if self._gpu_peak_flops and tokens_per_sec > 0:
            flops_per_sec = self._flops_per_token * tokens_per_sec
            d["perf/mfu"] = flops_per_sec / self._gpu_peak_flops

        # GPU memory
        if self.device == "cuda":
            d["perf/gpu_mem_allocated_gb"] = torch.cuda.memory_allocated() / 1e9
            d["perf/gpu_mem_reserved_gb"] = torch.cuda.memory_reserved() / 1e9

        # Optimizer step diagnostics (||Δθ||, ||m||, ||v||)
        if self._param_step_norm is not None:
            d["optim/param_step_norm"] = self._param_step_norm
        if self._momentum_norm is not None:
            d["optim/momentum_norm"] = self._momentum_norm
        if self._variance_norm is not None:
            d["optim/variance_norm"] = self._variance_norm
        for name, value in self._eps_bound_ratios.items():
            d[f"optim/{name}"] = value
        if self._effective_lr:
            for name, value in self._effective_lr.items():
                d[f"lr/{name}"] = value
        if self._angular_lr:
            for name, value in self._angular_lr.items():
                d[f"lr/angular_lr/{name}"] = value

        # Per-layer gradient norms (grads still live: zero_grad runs next step)
        if self.config.logging.log_grad_norms:
            for name, norm in metric_utils.compute_grad_norms(model).items():
                d[f"grad/norm/{name}"] = norm

        # Per-parameter weight norms
        if self.config.logging.log_weight_norms:
            for name, norm in metric_utils.compute_weight_norms(model).items():
                d[f"weight/norm/{name}"] = norm

        # Per-2D-weight spectral metrics (srank/pr)
        if self.config.logging.log_weight_svd_metrics:
            for name, m in metric_utils.compute_weight_svd_metrics(model).items():
                for metric, val in m.items():
                    d[f"weight/{metric}/{name}"] = val

        if self.config.logging.log_activation_norms:
            for name, rms in metric_utils.compute_activation_norm(model).items():
                d[f"train-act/norm/{name}"] = rms

        if self.config.logging.log_quant_metrics:
            for name, value in metric_utils.compute_quantization_metrics(model).items():
                d[f"train-quant/{name}"] = value

        self.logger.log(d, step=step)

        # Reset per-window counters/timer.
        self._grad_clip_steps = 0
        self._steps_since_log = 0
        self._tokens_since_log = 0
        self._t_last_log = now

        return d

    def eval_begin(self, model: torch.nn.Module | None = None) -> None:
        """Reset eval accumulators and open the activation window the eval loop fills.

        Every eval is a window, so there is no cadence check -- unlike the train
        window, which only opens on a log step. Resetting here cannot lose a train
        window: log_train reads and dispatches before _evaluate runs. `model` is
        optional, like on_eval_step's: without one there is nothing to monitor.
        """
        self._eval_loss_sum = 0.0
        self._eval_aux_sum = 0.0
        self._eval_n_batches = 0
        self._eval_bpb_tokens = 0
        self._eval_bpb_bytes = 0
        self._eval_acc_correct = 0
        self._eval_acc_total = 0
        if self.is_moe:
            self._eval_moe_expert_load = [[] for _ in range(self._n_moe_layers)]

        if model is None:
            return
        enabled = self.config.logging.log_activation_norms
        if enabled:
            reset_activation_stats(model)
        set_activation_monitoring_status(enabled)
        # Quantization is not measured in eval
        set_quantization_monitoring_status(False)

    def eval_end(self) -> None:
        """Close the window eval_begin opened.

        Separate from log_eval because the SFT train-accuracy pass runs between the
        val loop and the read: leaving the window armed would fold those forwards in.
        """
        set_activation_monitoring_status(False)

    def on_eval_step(
        self,
        loss: float,
        logits: torch.Tensor,
        labels: torch.Tensor,
        model: torch.nn.Module | None = None,
        aux_loss: float | None = None,
        tokenizer=None,
        eot_token_id: int | None = None,
    ) -> None:
        """Accumulate one eval batch's contributions (loss, accuracy, bpb, and
        MoE routing load for MaxVio).

        tokenizer (for bpb byte-counting) and eot_token_id (excluded from SFT
        accuracy) are passed per call rather than held on the tracker.
        """
        self._eval_loss_sum += loss
        self._eval_n_batches += 1
        if aux_loss is not None:
            self._eval_aux_sum += aux_loss

        if self.is_moe:
            for i, meta in enumerate(model.forward_meta()):
                self._eval_moe_expert_load[i].append(meta["expert_load"].clone())

        if self.config.task == "sft":
            c, t = metric_utils.count_correct(logits, labels, exclude_id=eot_token_id)
            self._eval_acc_correct += c
            self._eval_acc_total += t

        if tokenizer is not None and self.config.task == "pretrain":
            # Count loss-contributing tokens; decode them and count UTF-8 bytes.
            keep = labels.reshape(-1) != -100
            target_ids = labels.reshape(-1)[keep].tolist()
            self._eval_bpb_tokens += len(target_ids)
            self._eval_bpb_bytes += metric_utils.compute_decoded_byte_len(
                tokenizer, target_ids
            )

    def log_eval(
        self,
        step: int,
        model: torch.nn.Module | None = None,
        train_avg_acc: float | None = None,
    ) -> dict[str, float]:
        """Finalize accumulators into the eval log_dict, dispatch it, print the
        human-readable summary line, and return the dict.

        Routing by config.task ('pretrain' vs 'sft') matches train-time keys:
        - "pretrain": val/loss, val/perplexity, val/bpb (when tokenizer present)
        - "sft": val/loss, val/val_acc, val/train_acc (when provided)
        """
        n_batches = max(self._eval_n_batches, 1)
        avg_loss = self._eval_loss_sum / n_batches
        avg_aux_loss = (
            (self._eval_aux_sum / n_batches) if self._eval_aux_sum > 0 else None
        )
        tokens_per_byte = (
            self._eval_bpb_tokens / self._eval_bpb_bytes
            if self._eval_bpb_bytes > 0
            else None
        )
        avg_acc = (
            (self._eval_acc_correct / self._eval_acc_total)
            if (self.config.task == "sft" and self._eval_acc_total > 0)
            else None
        )

        d: dict[str, float] = {"val/loss": avg_loss}
        if self.config.task == "pretrain":
            d["val/perplexity"] = metric_utils.compute_perplexity(avg_loss)
            if tokens_per_byte is not None:
                d["val/bpb"] = metric_utils.compute_bits_per_byte(
                    avg_loss, tokens_per_byte
                )
        elif self.config.task == "sft":
            if avg_acc is not None:
                d["val/val_acc"] = avg_acc
            if train_avg_acc is not None:
                d["val/train_acc"] = train_avg_acc
        if self.is_moe and avg_aux_loss is not None:
            d["val/aux_loss"] = avg_aux_loss - self._aux_floor

        if self.is_moe and self._eval_moe_expert_load[0]:
            batch_load = [torch.stack(loads) for loads in self._eval_moe_expert_load]
            batch = metric_utils.compute_moe_batch_maxvio(batch_load)
            glob = metric_utils.compute_moe_global_maxvio(batch_load)
            for idx, bv, gv in zip(self._moe_layer_indices, batch, glob):
                d[f"val-moe/maxvio_batch/layer_{idx}"] = bv
                d[f"val-moe/maxvio_global/layer_{idx}"] = gv
            d["val-moe/maxvio_batch/mean"] = statistics.mean(batch)
            d["val-moe/maxvio_batch/max"] = max(batch)
            d["val-moe/maxvio_global/mean"] = statistics.mean(glob)
            d["val-moe/maxvio_global/max"] = max(glob)

        if model is not None and self.config.logging.log_activation_norms:
            for name, rms in metric_utils.compute_activation_norm(model).items():
                d[f"val-act/norm/{name}"] = rms

        self.logger.log(d, step=step)
        print(self._format_eval_msg(d, avg_loss))
        return d

    @staticmethod
    def _format_eval_msg(d: dict[str, float], avg_loss: float) -> str:
        """Build the human-readable eval summary line from the log_dict."""
        msg = f"\n[eval] val_loss={avg_loss:.4f}"
        if "val/perplexity" in d:
            msg += f" | val_ppl={d['val/perplexity']:.2f}"
        if "val/bpb" in d:
            msg += f" | val_bpb={d['val/bpb']:.4f}"
        if "val/val_acc" in d:
            msg += f" | val_acc={d['val/val_acc']:.4f}"
        if "val/train_acc" in d:
            msg += f" | train_acc={d['val/train_acc']:.4f}"
        if "val/aux_loss" in d:
            msg += f" | val_aux_loss={d['val/aux_loss']:.4f}"
        return msg


class TokenizerMetricsCollector:
    """Assembles tokenizer-training metrics and dispatches them via its logger.

    `eval_texts` (the held-out slice used to measure bytes/token) is passed per
    call rather than held on the tracker. Logs are keyed by vocab_size as the
    W&B step so curves plot against vocabulary growth.
    """

    def __init__(self, logger: WandbLogger):
        self.logger = logger

    def log_train(
        self, tokenizer: Tokenizer, vocab_size: int, eval_texts: list[str]
    ) -> None:
        """Log a per-step point (vocab_size, bytes_per_token) for a (partial or
        full) tokenizer."""
        self.logger.log(
            {
                "vocab_size": vocab_size,
                "bytes_per_token": metric_utils.compute_bytes_per_token(
                    tokenizer, eval_texts
                ),
            },
            step=vocab_size,
        )

    def log_eval(
        self, tokenizer: Tokenizer, vocab_size: int, eval_texts: list[str]
    ) -> None:
        """Log an eval point. Identical to log_train for now; kept separate so
        the two can diverge as eval-only metrics (coverage, OOV rate) are added.
        """
        self.logger.log(
            {
                "vocab_size": vocab_size,
                "bytes_per_token": metric_utils.compute_bytes_per_token(
                    tokenizer, eval_texts
                ),
            },
            step=vocab_size,
        )
