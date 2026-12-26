"""Stateless metric computations."""

import math
import statistics

import torch

from src.metrics.activation import ActivationStats
from src.metrics.quant import QuantizationStats
from src.model.transformer import TransformerLM
from src.quant.constants import EPS
from src.training.optimizer import (
    CompositeOptimizer,
    broadcast_adam_mini_rows,
    adjust_muon_lr,
    is_hidden_matrix,
    muon_matrix_norms,
)
from src.utils.config import TrainConfig

# ---------------------------------------------------------------------------
# Tensor norms
# ---------------------------------------------------------------------------


def compute_grad_norms(model: torch.nn.Module) -> dict[str, float]:
    """Return L2 gradient norms; use the median over nonzero 3D experts."""
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        # torch.compile wraps model in OptimizedModule, prepending "_orig_mod."
        name = name.removeprefix("_orig_mod.")
        grad = param.grad.data
        if grad.ndim == 3:
            per_expert = grad.flatten(1).norm(2.0, dim=1)
            live = per_expert[per_expert > 0]
            norms[name] = live.median().item() if live.numel() else 0.0
        else:
            norms[name] = grad.norm(2.0).item()
    return norms


def compute_activation_norm(model: torch.nn.Module) -> dict[str, float]:
    """Return activation RMS keyed by the parent linear path."""
    norms: dict[str, float] = {}
    for name, module in model.named_modules():
        if not isinstance(module, ActivationStats):
            continue
        count = module.count.item()
        if count == 0:
            continue
        # the accumulator is a child of the Linear whose input it measures
        name = name.removeprefix("_orig_mod.")
        norms[name.rsplit(".", 1)[0]] = math.sqrt(module.energy.item() / count)
    return norms


def compute_weight_norms(model: torch.nn.Module) -> dict[str, float]:
    """Return L2 weight norms keyed by parameter name"""
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if not param.is_floating_point():
            continue
        name = name.removeprefix("_orig_mod.")
        weight = param.detach()
        if weight.ndim == 3:
            norms[name] = weight.flatten(1).norm(2.0, dim=1).median().item()
        else:
            norms[name] = weight.norm(2.0).item()
    return norms


# ---------------------------------------------------------------------------
# MoE load balance (MaxVio, arXiv:2408.15664)
# ---------------------------------------------------------------------------


def compute_maxvio(expert_counts: torch.Tensor) -> float:
    """Return an MoE layer's maximum relative expert-load violation."""
    counts = expert_counts.float()
    mean = counts.mean()
    if mean == 0:
        return 0.0
    return ((counts.max() - mean) / mean).item()


def compute_moe_unrouted_expert_count(load_per_layer: list[torch.Tensor]) -> list[int]:
    """Per-layer count of experts that received no token, in list order."""
    return [int((counts == 0).sum()) for counts in load_per_layer]


def compute_moe_maxvio(load_per_layer: list[torch.Tensor]) -> list[float]:
    """Per-layer MaxVio from accumulated expert load counts, in list order."""
    return [compute_maxvio(c) for c in load_per_layer]


def compute_moe_global_maxvio(load_per_layer: list[torch.Tensor]) -> list[float]:
    """Return batch-summed MaxVio for each MoE layer."""
    return [compute_maxvio(loads.sum(0)) for loads in load_per_layer]


def compute_moe_batch_maxvio(load_per_layer: list[torch.Tensor]) -> list[float]:
    """Return mean per-batch MaxVio for each MoE layer."""
    return [
        statistics.mean([compute_maxvio(row) for row in loads])
        for loads in load_per_layer
    ]


# ---------------------------------------------------------------------------
# Weight spectral metrics (SVD)
# ---------------------------------------------------------------------------


def _unit_frobenius(weight: torch.Tensor) -> torch.Tensor:
    """Normalize each matrix by its Frobenius norm, leaving zero matrices at zero."""
    weight = weight.to(torch.promote_types(weight.dtype, torch.float32))
    tiny = torch.finfo(weight.dtype).tiny
    scaled = weight / weight.abs().amax(dim=(-2, -1), keepdim=True).clamp_min_(tiny)
    norm = torch.linalg.vector_norm(scaled, dim=(-2, -1), keepdim=True)
    return scaled.div_(norm.clamp_min_(tiny))


def _spectral_energy(weight: torch.Tensor) -> torch.Tensor:
    """Return descending squared singular values, up to one positive scale per slice."""
    w = _unit_frobenius(weight.float())
    m, k = w.shape[-2], w.shape[-1]
    gram = w @ w.transpose(-2, -1) if m <= k else w.transpose(-2, -1) @ w
    try:
        eig = torch.linalg.eigvalsh(gram)  # ascending, (..., min(m, k))
        return eig.clamp_min(0).flip(-1)  # descending sigma^2
    except RuntimeError:
        return torch.linalg.svdvals(w).pow(2)  # descending sigma^2


def _svd_metrics(weight: torch.Tensor) -> dict[str, float]:
    """Return median stable rank and participation ratio over nonzero-energy slices."""
    energy = _spectral_energy(weight)  # (..., k) descending σ²
    energy = energy.reshape(-1, energy.shape[-1])  # (E, k); E == 1 for 2D
    total = energy.sum(-1)
    live = total > 0

    metrics = {"srank": 0.0, "pr": 0.0}
    if bool(live.any()):
        energy, total = energy[live], total[live]
        srank = total / energy[:, 0]  # stable rank ‖W‖_F²/σ_max² (collapse canary)
        pr = total.pow(2) / energy.pow(2).sum(-1)  # participation ratio (Σσ²)²/Σσ⁴
        metrics = {"srank": srank.median().item(), "pr": pr.median().item()}
    return metrics


def compute_weight_svd_metrics(model: torch.nn.Module) -> dict[str, dict[str, float]]:
    """Return spectral metrics for non-embedding 2D and 3D weights."""
    metrics: dict[str, dict[str, float]] = {}
    for name, param in model.named_parameters():
        if param.ndim not in (2, 3) or not param.is_floating_point():
            continue
        name = name.removeprefix("_orig_mod.")
        if name.startswith("rope.") or "emb" in name:
            continue
        metrics[name] = _svd_metrics(param.detach())
    return metrics


# ---------------------------------------------------------------------------
# Optimizer step diagnostics (||Δθ||, ||m||, ||v||)
# ---------------------------------------------------------------------------


def snapshot_params(model: torch.nn.Module) -> list[torch.Tensor]:
    """Clone trainable parameters for `compute_param_step_norm`."""
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def compute_param_step_norm(
    model: torch.nn.Module, snapshot: list[torch.Tensor]
) -> float:
    """Return the L2 norm of parameter changes since a snapshot."""
    total_sq: torch.Tensor | None = None
    params = (p for p in model.parameters() if p.requires_grad)
    for p, p_before in zip(params, snapshot, strict=True):
        sq = (p.detach() - p_before).pow(2).sum()
        total_sq = sq if total_sq is None else total_sq + sq
    return total_sq.sqrt().item() if total_sq is not None else 0.0


def _optimizer_groups(optimizer: CompositeOptimizer) -> dict:
    groups_by_family = {}
    for child in (optimizer.matrix, optimizer.fallback):
        family = child.family
        if family == "adam-mini":
            family = "adam"
        elif family == "muonh":
            family = "muon"
        groups_by_family.setdefault(family, []).extend(
            (child, group) for group in child.param_groups
        )
    return groups_by_family


@torch.no_grad()
def compute_optimizer_state_norms(optimizer: CompositeOptimizer) -> dict[str, float]:
    """Return model-wide L2 norms of initialized buffers by optimizer family."""
    buffer_names = {
        "adam": {"exp_avg": "adam_momentum_norm", "exp_avg_sq": "adam_variance_norm"},
        "muon": {"momentum_buffer": "muon_momentum_norm"},
        "lion": {"exp_avg": "lion_momentum_norm"},
    }
    metrics = {}
    for family, groups in _optimizer_groups(optimizer).items():
        states = [
            child.state[param]
            for child, group in groups
            for param in group["params"]
            if param in child.state
        ]
        for key, name in buffer_names[family].items():
            buffers = [state[key] for state in states if key in state]
            if buffers:
                norms = torch._foreach_norm(buffers)
                metrics[name] = torch.stack(norms).norm().item()
    return metrics


def _active_parameters(child, group: dict, family: str, group_idx: int):
    names = group.get("param_names")
    for param_idx, param in enumerate(group["params"]):
        state = child.state.get(param)
        if param.grad is None or not state or not param.numel():
            continue
        name = (
            names[param_idx].removeprefix("_orig_mod.")
            if names is not None
            else f"{family}/group_{group_idx}/param_{param_idx}"
        )
        yield name, param, state


def _adam_rms(group: dict, state: dict) -> torch.Tensor:
    variance = state.get("max_exp_avg_sq") if group["amsgrad"] else None
    if variance is None:
        variance = state["exp_avg_sq"]
    step = state["step"]
    if isinstance(step, torch.Tensor):
        step = step.item() if step.is_cpu else step.double()
    correction = 1 - group["betas"][1] ** step
    rms = variance.to(torch.promote_types(variance.dtype, torch.float32), copy=True)
    return rms.sqrt_().div_(correction**0.5)


@torch.no_grad()
def compute_eps_bound_ratios(optimizer: CompositeOptimizer) -> dict[str, float]:
    """Fraction of positive denominators strictly below epsilon, before clamping."""
    keys = []
    counts = []

    def record(metric, name, values, eps):
        positive = values > 0
        keys.append((metric, name))
        counts.extend(((positive & (values < eps)).sum(), positive.sum()))

    for family, groups in _optimizer_groups(optimizer).items():
        if family == "lion":
            continue
        for group_idx, (child, group) in enumerate(groups):
            hyperball_norms = getattr(child, "hyperball_norms", None)
            for name, param, state in _active_parameters(
                child, group, family, group_idx
            ):
                if family == "adam":
                    record("adam", name, _adam_rms(group, state), group["adam_eps"])
                else:
                    update = state["momentum_buffer"]
                    if group["nesterov"]:
                        update = torch.lerp(param.grad, update, group["momentum"])
                    # Match the input precision used by Newton-Schulz.
                    norms = muon_matrix_norms(
                        update.bfloat16(), group.get("head_layout")
                    )
                    record("muon", name, norms, group["muon_eps"])

                if hyperball_norms is not None and param in hyperball_norms:
                    direction_norm, unprojected_norm = hyperball_norms[param]
                    eps = group["hyperball_eps"]
                    record("hyperball_direction", name, direction_norm, eps)
                    record("hyperball_projection", name, unprojected_norm, eps)

    if not counts:
        return {}
    # Transfer all counts once and weight global ratios by eligible values.
    parameter_ratios = {}
    totals = {}
    pairs = torch.stack(counts).view(-1, 2).tolist()
    for (metric, name), (hits, eligible) in zip(keys, pairs, strict=True):
        if not eligible:
            continue
        key = f"{metric}_eps_bound_ratio"
        parameter_ratios[f"{key}/{name}"] = hits / eligible
        total_hits, total_eligible = totals.get(key, (0, 0))
        totals[key] = total_hits + hits, total_eligible + eligible
    global_ratios = {key: hits / eligible for key, (hits, eligible) in totals.items()}
    return global_ratios | parameter_ratios


@torch.no_grad()
def compute_effective_lr(optimizer: CompositeOptimizer) -> dict[str, float]:
    """Return RMS effective LRs, using the median expert RMS for stacked weights."""

    metrics = {}
    for family, groups in _optimizer_groups(optimizer).items():
        named_sizes = []
        tensor_norms = []
        squared_norms = []
        count = 0
        for group_idx, (child, group) in enumerate(groups):
            lr = group["lr"]
            for name, param, state in _active_parameters(
                child, group, family, group_idx
            ):
                size = param.numel()
                if family == "adam":
                    rates = _adam_rms(group, state).add_(group["adam_eps"])
                    torch.div(lr, rates, out=rates)
                    if child.family == "adam-mini" and group.get("head_layout"):
                        rates = broadcast_adam_mini_rows(rates, group["head_layout"])
                elif family == "muon":
                    momentum = group["momentum"]
                    rate = lr
                    if abs(momentum) < 1:
                        noise_variance = (1 - momentum) / (1 + momentum)
                        if group["nesterov"]:
                            noise_variance *= 1 + 2 * momentum * (1 - momentum**2)
                        rate = lr / math.sqrt(noise_variance)
                    elif lr != 0:
                        rate = math.nan

                    rows, cols = param.shape[-2:]
                    if child.family == "muonh":
                        # Unit Frobenius norm before projection onto the weight sphere.
                        rates = state["radius"] * (rate / math.sqrt(rows * cols))
                        if group.get("head_layout"):
                            rates = rates.norm(dtype=torch.float64)
                    else:
                        rate = adjust_muon_lr(rate, group["adjust_lr_fn"], rows, cols)
                        # A full-rank polar factor has squared Frobenius norm min(rows, cols).
                        rates = rate / math.sqrt(max(rows, cols))
                else:
                    rates = lr

                if not isinstance(rates, torch.Tensor):
                    rates = torch.tensor(rates, dtype=torch.float64, device="cpu")
                coordinates_per_rate = size // rates.numel()
                if rates.ndim == 3:
                    expert_norms = torch.linalg.vector_norm(
                        rates, dim=(-2, -1), dtype=torch.float64
                    )
                    norm = expert_norms.median()
                    rate_count = rates.shape[-2] * rates.shape[-1]
                    squared_norm = expert_norms.square().sum()
                else:
                    norm = torch.linalg.vector_norm(rates, dtype=torch.float64)
                    rate_count = rates.numel()
                    squared_norm = norm.square()
                named_sizes.append((name, rate_count))
                tensor_norms.append(norm)
                squared_norms.append(squared_norm * coordinates_per_rate)
                count += size

        if not squared_norms:
            continue
        total = torch.stack(squared_norms).sum()
        total_sum, *norms = torch.stack([total, *tensor_norms]).tolist()
        metrics[f"eff_lr_{family}"] = math.sqrt(total_sum / count)
        for (name, rate_count), norm in zip(named_sizes, norms, strict=True):
            metrics[f"eff_lr/{name}"] = norm / math.sqrt(rate_count)
    return metrics


@torch.no_grad()
def compute_rotation_angle(
    model: torch.nn.Module, snapshot: list[torch.Tensor]
) -> dict[str, float]:
    """Return rotation angles in radians, taking the median over valid experts."""
    names = []
    chords = []
    trainable = (
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    )
    for (name, after), before in zip(trainable, snapshot, strict=True):
        if after.numel() == 0 or not is_hidden_matrix(name, after):
            continue
        has_direction = after.any(dim=(-2, -1)) & before.any(dim=(-2, -1))
        delta = _unit_frobenius(after).sub_(_unit_frobenius(before))
        chord = torch.linalg.vector_norm(delta, dim=(-2, -1))
        chord.masked_fill_(~has_direction, math.nan)
        if chord.ndim:
            chord = chord.nanmedian()
        chords.append(chord)
        names.append(name.removeprefix("_orig_mod."))

    if not chords:
        return {}
    values = torch.stack(chords).tolist()
    return {
        name: 2 * math.asin(min(chord / 2, 1.0))
        for name, chord in zip(names, values, strict=True)
        if not math.isnan(chord)
    }


# ---------------------------------------------------------------------------
# Quantization error
# ---------------------------------------------------------------------------


def compute_quantization_metrics(model: torch.nn.Module) -> dict[str, float]:
    """Return quantization metrics for populated sites as `<metric>/<site>` floats."""
    metrics = {}
    has_data = {}
    for module in model.modules():
        if not isinstance(module, QuantizationStats):
            continue
        src_sq, err_sq, under, numel, nonzero = (
            getattr(module, name) for name in QuantizationStats.FIELDS
        )
        keep = (numel[0] > 0).float()
        sqnr = 20.0 * torch.log10(
            src_sq.sqrt().clamp_min(EPS) / err_sq.sqrt().clamp_min(EPS)
        )
        underflow_rate = under / nonzero.clamp_min(1.0)
        for name, value in {
            "sqnr": sqnr[0],
            "underflow_rate": underflow_rate[0],
        }.items():
            key = f"{name}/{module.key}"
            metrics[key] = value
            has_data[key] = keep
    if not metrics:
        return {}
    keys = list(metrics)
    combined = torch.stack(
        [metrics[k] for k in keys] + [has_data[k] for k in keys]
    ).tolist()  # one sync
    n = len(keys)
    return {k: v for k, v, keep in zip(keys, combined[:n], combined[n:]) if keep}


# ---------------------------------------------------------------------------
# Generic reducers
# ---------------------------------------------------------------------------


def compute_statistics(values: list[float]) -> dict[str, float]:
    """Return mean, median, maximum, and minimum, or `{}` if empty."""
    if not values:
        return {}
    return {
        "mean": sum(values) / len(values),
        "median": statistics.median(values),
        "max": max(values),
        "min": min(values),
    }


# ---------------------------------------------------------------------------
# Eval primitives
# ---------------------------------------------------------------------------


def count_correct(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    exclude_id: int | None = None,
) -> tuple[int, int]:
    """Return correct and eligible prediction counts."""
    preds = logits.argmax(dim=-1)
    mask = labels != ignore_index
    if exclude_id is not None:
        mask = mask & (labels != exclude_id)
    correct = (preds[mask] == labels[mask]).sum().item()
    total = int(mask.sum().item())
    return int(correct), total


def compute_decoded_byte_len(tokenizer, token_ids: list[int]) -> int:
    """Return the UTF-8 byte length of decoded token IDs."""
    return len(tokenizer.decode(token_ids, skip_special_tokens=True).encode("utf-8"))


def compute_bytes_per_token(tokenizer, texts: list[str]) -> float:
    """Return UTF-8 bytes per token across `texts`."""
    n_bytes = 0
    n_tokens = 0
    for t in texts:
        n_bytes += len(t.encode("utf-8"))
        n_tokens += len(tokenizer.encode(t, add_special_tokens=False).ids)
    if n_tokens == 0:
        raise ValueError("no tokens produced; corpus may be empty")
    return n_bytes / n_tokens


def compute_perplexity(loss: float, cap: float = 1e6) -> float:
    """Return capped `exp(loss)`."""
    return min(float(torch.exp(torch.tensor(loss))), cap)


def compute_bits_per_byte(loss: float, tokens_per_byte: float) -> float:
    """Convert a nats/token loss to bits/byte: loss * tokens_per_byte / ln(2)."""
    return loss * tokens_per_byte / math.log(2)


# ---------------------------------------------------------------------------
# Parameter counts
# ---------------------------------------------------------------------------


def count_parameters(config: TrainConfig) -> dict[str, int]:
    """Return total, non-embedding, and active parameter counts."""
    return TransformerLM.compute_parameters(config.model, config.max_seq_len)


# ---------------------------------------------------------------------------
# FLOPs
# ---------------------------------------------------------------------------


def compute_flops_per_token(config: TrainConfig) -> int:
    """Return total training FLOPs per token."""
    fwd_total = TransformerLM.compute_flops(config.model, config.max_seq_len)
    return fwd_total * 3  # fwd + bwd (2x); no activation recomputation


# ---------------------------------------------------------------------------
# GPU peak FLOPS estimation (for MFU)
# ---------------------------------------------------------------------------


def estimate_gpu_peak_flops(device: str) -> float | None:
    """Estimate bf16/fp16 GPU peak FLOPS, or `None` if unknown."""
    if device != "cuda":
        return None
    name = torch.cuda.get_device_properties(0).name.lower()
    # bf16/fp16 tensor-core peak TFLOPS for common GPUs
    gpu_tflops = [
        ("h100-sxm", 990),
        ("h100", 756),
        ("a100-sxm", 312),
        ("a100-pcie", 250),
        ("a100", 312),
        ("l40s", 362),
        ("l40", 181),
        ("rtx pro 6000 blackwell", 503.8),
        ("rtx 6000 ada", 364.2),
        ("5090", 104.8),
        ("5080", 56.28),
        ("5060 ti", 23.7),
        ("4090", 165),
        ("4080", 97),
        ("3090", 71),
        ("3080", 47),
    ]
    for key, tflops in gpu_tflops:
        if key in name:
            return tflops * 1e12 * torch.cuda.device_count()
    return None
