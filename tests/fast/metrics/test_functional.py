"""Tests for src.metrics.functional — the pure metric-computation layer.

These are stateless functions (numbers/tensors in, numbers/dicts out), so the
tests assert directly on returned values with no logger or tracker involved.
"""

import math
import statistics

import pytest
import torch

from src.model import build_model
from src.model.transformer import TransformerLM
from src.training.optimizer import CompositeOptimizer, build_optimizer
from src.metrics import functional as metric_utils
from src.utils.config import ModelConfig, OptimizerConfig, TrainConfig, TrainingConfig
from tests.fast.layers.helper import (
    ATTN_IMPLEMENTATION,
    make_attn_mask,
    skip_if_unsupported,
)

# ---------------------------------------------------------------------------
# Small model configs matching real architectures. Factories rather than
# constants so they can pick up the parametrized attn_implementation.
# ---------------------------------------------------------------------------


def _gpt2_cfg(impl):
    return ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "mha",
                "attn_kwargs": {"n_heads": 2, "attn_implementation": impl},
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {"bias": True, "activation_cls": "gelu"},
            }
        ],
    )


def _qwen3_cfg(impl):
    return ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "qk_norm": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
    )


def _qwen3_moe_cfg(impl):
    return ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "qk_norm": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "n_routed_experts": 4,
                    "aux_loss": True,
                    "aux_loss_coef": 1e-3,
                    "n_routed_experts_per_token": 2,
                    "intermediate_size": 128,
                },
            }
        ],
    )


def _gpt2_attn_res_cfg(impl):
    return ModelConfig(
        n_layers=4,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "mha",
                "attn_kwargs": {"n_heads": 2, "attn_implementation": impl},
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {"bias": True, "activation_cls": "gelu"},
            }
        ],
        residual_cls="attn_res",
        residual_kwargs={"seal_block_size": 2},
    )


def _qwen3_attn_res_cfg(impl):
    return ModelConfig(
        n_layers=4,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 2,
                    "n_kv_heads": 1,
                    "qk_norm": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
        residual_cls="attn_res",
        residual_kwargs={"seal_block_size": 2},
    )


_CFG_FACTORIES = {
    "gpt2": _gpt2_cfg,
    "qwen3": _qwen3_cfg,
    "qwen3_moe": _qwen3_moe_cfg,
    "gpt2_attn_res": _gpt2_attn_res_cfg,
    "qwen3_attn_res": _qwen3_attn_res_cfg,
}


class _FakeTrainConfig:
    """Minimal config for build_model."""

    def __init__(self, model_cfg: ModelConfig):
        self.model = model_cfg
        self.max_seq_len = 128
        self.training = TrainingConfig()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _populate_grads(model, vocab_size: int, impl: str):
    """Run a forward/backward pass to populate .grad on all parameters."""
    idx = torch.randint(0, vocab_size, (1, 16))
    position_ids = torch.arange(16).unsqueeze(0)
    attn_mask, _ = make_attn_mask("causal", impl, position_ids, torch.float32)
    attn_masks = [attn_mask] * model.config.n_layers
    out = model(idx, position_ids=position_ids, attn_masks=attn_masks)
    out.logits.sum().backward()


def _expected_grad_keys(model: torch.nn.Module) -> set[str]:
    """Derive expected raw (un-prefixed) grad-norm keys from named_parameters."""
    keys = set()
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        keys.add(name.removeprefix("_orig_mod."))
    return keys


# ---------------------------------------------------------------------------
# Optimizer step diagnostics: snapshot / param-step / momentum / variance
# ---------------------------------------------------------------------------


def test_snapshot_and_param_step_norm_match_l2_of_diff():
    """compute_param_step_norm = sqrt(sum((p_after - p_before)^2))."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    snapshot = metric_utils.snapshot_params(model)
    delta = 0.1
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.full_like(p, delta))
    n_params = sum(p.numel() for p in model.parameters())
    expected = delta * math.sqrt(n_params)
    actual = metric_utils.compute_param_step_norm(model, snapshot)
    assert math.isclose(actual, expected, rel_tol=1e-5)


def test_param_step_norm_zero_when_unchanged():
    """No update → step norm exactly 0."""
    model = torch.nn.Linear(4, 2)
    snapshot = metric_utils.snapshot_params(model)
    assert metric_utils.compute_param_step_norm(model, snapshot) == 0.0


def test_compute_rotation_angle_precision():
    dtype = torch.float32
    atol = 1.7e-7

    model = torch.nn.Module()
    model.matrix = torch.nn.Parameter(torch.tensor([[0, 5]], dtype=dtype))
    model.reversed = torch.nn.Parameter(torch.tensor([[-1, 0]], dtype=dtype))
    model.zero = torch.nn.Parameter(torch.zeros(1, 2, dtype=dtype))
    model.experts = torch.nn.Parameter(
        torch.tensor(
            [[[1, 1e-6]], [[0, 0]], [[2, 0]], [[0, 1e22]], [[1, 0]], [[-1, 0]]],
            dtype=dtype,
        )
    )
    snapshot = [
        torch.tensor([[3, 4]], dtype=dtype),
        torch.tensor([[1, 0]], dtype=dtype),
        torch.tensor([[1, 0]], dtype=dtype),
        torch.tensor(
            [[[1, 0]], [[1, 0]], [[1, 0]], [[1e-30, 0]], [[0, 0]], [[1, 0]]],
            dtype=dtype,
        ),
    ]
    compiled = torch.compile(model, backend="eager")
    assert metric_utils.compute_rotation_angle(compiled, snapshot) == pytest.approx(
        {
            "matrix": math.acos(0.8),
            "reversed": math.pi,
            "experts": math.atan(1e-6),
        },
        rel=0,
        abs=atol,
    )

    assert metric_utils.compute_rotation_angle(torch.nn.ParameterList(), []) == {}


@pytest.mark.parametrize("nesterov", [False, True])
def test_compute_eps_bound_ratio_precision(nesterov):
    experts = torch.nn.Parameter(torch.ones(6, 1, 1))
    bias = torch.nn.Parameter(torch.ones(4))
    inactive = torch.nn.Parameter(torch.ones(2))
    optimizer = CompositeOptimizer(
        [{"params": [("_orig_mod.experts", experts)]}],
        [{"params": [("bias", bias), ("inactive", inactive)]}],
        lr=0.1,
        matrix_cls="muonw",
        matrix_kwargs={"momentum": 0.5, "nesterov": nesterov, "muon_eps": 0.75},
        fallback_kwargs={"betas": (0.0, 0.75), "adam_eps": 0.5, "amsgrad": True},
    )
    assert metric_utils.compute_eps_bound_ratio(optimizer) == {}
    experts.grad = torch.tensor([0.0, 0.5, 1.0, 1.25, 1.75, 0.999]).view_as(experts)
    bias.grad = torch.tensor([0.0, 0.25, 0.5, 0.6875])
    inactive.grad = torch.zeros_like(inactive)
    optimizer.step()

    # Nesterov scales by 0.75, rounding the last input to the BF16 threshold.
    muon_ratio = 1 / 5 if nesterov else 4 / 5
    assert metric_utils.compute_eps_bound_ratio(optimizer) == {
        "adam_eps_bound_ratio": 1 / 3,
        "adam_eps_bound_ratio/bias": 1 / 3,
        "muon_eps_bound_ratio": muon_ratio,
        "muon_eps_bound_ratio/experts": muon_ratio,
    }
    experts.grad = None
    bias.grad.zero_()
    optimizer.step()
    # Only AMSGrad's maximum keeps the last element above epsilon.
    assert metric_utils.compute_eps_bound_ratio(optimizer) == {
        "adam_eps_bound_ratio": 2 / 3,
        "adam_eps_bound_ratio/bias": 2 / 3,
    }


def test_compute_effective_lr_precision():
    first = torch.nn.Parameter(torch.zeros(2, 1, 2))
    second = torch.nn.Parameter(torch.zeros(3))
    inactive = torch.nn.Parameter(torch.zeros(4))
    adam = CompositeOptimizer(
        [
            {
                "params": [("_orig_mod.first", first)],
                "lr": 0.2,
                "betas": (0.9, 0.5),
                "adam_eps": 0.1,
                "amsgrad": True,
            },
        ],
        [
            {
                "params": [
                    ("_orig_mod.second", second),
                    ("_orig_mod.inactive", inactive),
                ],
                "lr": 0.4,
                "betas": (0.9, 0.75),
                "adam_eps": 0.2,
            },
        ],
        lr=0.2,
        matrix_cls="adamw",
        fallback_cls="adamw",
    )
    first.grad = torch.tensor([[[3.0, 1.0]], [[2.0, 4.0]]])
    inactive.grad = torch.ones_like(inactive)
    assert metric_utils.compute_effective_lr(adam) == {}
    adam.step()
    inactive.grad = None
    first.grad = torch.tensor([[[1.0, 2.0]], [[3.0, 1.0]]])
    second.grad = torch.tensor([4.0, 0.0, 2.0])
    adam.step()

    # The two experts have corrected AMSGrad maxima [6, 3] and [22/3, 32/3].
    rates = [
        0.2 / (math.sqrt(6) + 0.1),
        0.2 / (math.sqrt(3) + 0.1),
        0.2 / (math.sqrt(22 / 3) + 0.1),
        0.2 / (math.sqrt(32 / 3) + 0.1),
        0.4 / 4.2,
        2.0,
        0.4 / 2.2,
    ]
    first_rms = math.sqrt(statistics.mean(rate**2 for rate in rates[2:4]))
    second_rms = math.sqrt(statistics.mean(rate**2 for rate in rates[4:]))
    total_rms = math.sqrt(statistics.mean(rate**2 for rate in rates))
    assert metric_utils.compute_effective_lr(adam) == pytest.approx(
        {
            "eff_lr/first": first_rms,
            "eff_lr/second": second_rms,
            "eff_lr_adam": total_rms,
        }
    )


@pytest.mark.parametrize("matrix_cls", ["adamw", "adamc", "adamh"])
def test_compute_effective_lr_anonymous(matrix_cls):
    active = torch.nn.Parameter(torch.zeros(1, 1))
    skipped = torch.nn.Parameter(torch.zeros(1, 1))
    later = torch.nn.Parameter(torch.zeros(1, 1))
    anonymous = CompositeOptimizer(
        [{"params": [active, skipped, later]}],
        [],
        lr=0.4,
        matrix_cls=matrix_cls,
        matrix_kwargs={"adam_eps": 0.5},
        fallback_cls="adamw",
    )
    active.grad = torch.tensor([[1.5]])
    later.grad = torch.tensor([[3.5]])
    anonymous.step()
    assert metric_utils.compute_effective_lr(anonymous) == pytest.approx(
        {
            "eff_lr/adam/group_0/param_0": 0.2,
            "eff_lr/adam/group_0/param_2": 0.1,
            "eff_lr_adam": math.sqrt((0.2**2 + 0.1**2) / 2),
        }
    )


def test_compute_effective_lr_lion():
    first = torch.nn.Parameter(torch.zeros(2, 1))
    second = torch.nn.Parameter(torch.zeros(3))
    optimizer = CompositeOptimizer(
        [
            {"params": [("first", first)]},
        ],
        [
            {"params": [("second", second)], "lr": 0.3},
        ],
        lr=0.1,
        matrix_cls="lion",
        fallback_cls="lion",
    )
    first.grad = torch.zeros_like(first)
    second.grad = torch.zeros_like(second)
    optimizer.step()
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {
            "eff_lr/first": 0.1,
            "eff_lr/second": 0.3,
            "eff_lr_lion": math.sqrt((2 * 0.1**2 + 3 * 0.3**2) / 5),
        }
    )


@pytest.mark.parametrize(
    "momentum, tall_rate, wide_rate, total",
    [
        (0.0, 0.1414213562, 0.06, 0.0898483571),
        (0.5, 0.2449489743, 0.0785584405, 0.1444020362),
        (1.0, math.nan, math.nan, math.nan),
    ],
)
def test_compute_effective_lr_muon(momentum, tall_rate, wide_rate, total):
    tall = torch.nn.Parameter(torch.ones(3, 2))
    wide = torch.nn.Parameter(torch.ones(2, 8))
    optimizer = CompositeOptimizer(
        [
            {
                "params": [("tall", tall)],
                "nesterov": False,
                "adjust_lr_fn": "original",
            },
            {
                "params": [("wide", wide)],
                "lr": 0.3,
                "adjust_lr_fn": "match_rms_adamw",
            },
        ],
        [],
        lr=0.2,
        matrix_cls="muonw",
        matrix_kwargs={"momentum": momentum},
        fallback_cls="adamw",
    )
    tall.grad = torch.zeros_like(tall)
    wide.grad = torch.zeros_like(wide)
    optimizer.step()
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {"eff_lr/tall": tall_rate, "eff_lr/wide": wide_rate, "eff_lr_muon": total},
        nan_ok=True,
    )


@pytest.mark.parametrize("matrix_cls", ["muonw", "muonh"])
@pytest.mark.parametrize("qk_per_head", [False, True])
@pytest.mark.parametrize("v_per_head", [False, True])
def test_compute_effective_lr_muon_per_head(matrix_cls, qk_per_head, v_per_head):
    # Two scalar keys with radii 1 and 3, and two values with radii 2 and 0.
    layout = ((1, qk_per_head), (2, v_per_head)) if qk_per_head or v_per_head else None
    weight = torch.nn.Parameter(
        torch.tensor([1.0, 2.0, 0.0, 3.0, 0.0, 0.0]).view(-1, 1)
    )
    options = {"momentum": 0.0, "muon_eps": 0.75, "ns_steps": 0}
    if matrix_cls == "muonh":
        options["hyperball_eps"] = 0.6
    optimizer = CompositeOptimizer(
        [{"params": [("kv", weight)], "head_layout": layout}],
        [],
        lr=0.5,
        matrix_cls=matrix_cls,
        matrix_kwargs=options,
    )
    optimizer.matrix.hyperball_norms = {}
    weight.grad = torch.tensor([0.25, 1.0, 0.5, 2.0, 0.0, 0.0]).view_as(weight)
    optimizer.step()

    rate = 0.5 * math.sqrt(14 / 6) if matrix_cls == "muonh" else 0.5
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {"eff_lr/kv": rate, "eff_lr_muon": rate}
    )
    ratios = metric_utils.compute_eps_bound_ratio(optimizer)
    expected = 1 / 3 if qk_per_head else 0
    assert (
        ratios["muon_eps_bound_ratio"] == ratios["muon_eps_bound_ratio/kv"] == expected
    )
    if matrix_cls == "muonh":
        assert ratios["hyperball_direction_eps_bound_ratio/kv"] == expected
        assert ratios["hyperball_projection_eps_bound_ratio/kv"] == 0


@pytest.mark.parametrize("matrix_cls", ["adamw-mini", "adamc-mini", "adamw"])
def test_compute_effective_lr_adam_head_layout(matrix_cls):
    # Equal gradients within each key head yield the same rates for all variants.
    weight = torch.nn.Parameter(torch.ones(6, 1))
    norm = torch.nn.Parameter(torch.ones(4))
    options = {"betas": (0.0, 0.0), "adam_eps": 1.0}
    optimizer = CompositeOptimizer(
        [{"params": [("kv", weight)], "head_layout": ((2, True), (1, False))}],
        [{"params": [("norm.weight", norm)]}],
        lr=1.0,
        matrix_cls=matrix_cls,
        matrix_kwargs=options,
        fallback_cls="adamw-mini",
        fallback_kwargs=options,
    )
    weight.grad = torch.tensor([1.0, 1.0, 3.0, 0.5, 0.5, 7.0]).view_as(weight)
    norm.grad = torch.tensor([0.0, 0.5, 1.0, 3.0])
    optimizer.step()
    weight_squared_rate = 2 / 4 + 1 / 16 + 2 / 2.25 + 1 / 64
    norm_squared_rate = 1 + 1 / 2.25 + 1 / 4 + 1 / 16
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {
            "eff_lr/kv": math.sqrt(weight_squared_rate / 6),
            "eff_lr/norm.weight": math.sqrt(norm_squared_rate / 4),
            "eff_lr_adam": math.sqrt((weight_squared_rate + norm_squared_rate) / 10),
        }
    )
    weight_hits, weight_eligible = (2, 6) if matrix_cls == "adamw" else (1, 4)
    assert metric_utils.compute_eps_bound_ratio(optimizer) == {
        "adam_eps_bound_ratio": (weight_hits + 1) / (weight_eligible + 3),
        "adam_eps_bound_ratio/kv": weight_hits / weight_eligible,
        "adam_eps_bound_ratio/norm.weight": 1 / 3,
    }


def test_compute_effective_lr_hybrid():
    # The two 2x3 experts have radii 2 and 4, the 2x2 matrix has radius 1.
    experts = torch.zeros(2, 2, 3)
    experts[:, 0, 0] = torch.tensor([2.0, 4.0])
    experts = torch.nn.Parameter(experts)
    matrix = torch.nn.Parameter(torch.full((2, 2), 0.5))
    bias = torch.nn.Parameter(torch.ones(3))
    optimizer = CompositeOptimizer(
        [{"params": [("experts", experts), ("matrix", matrix)]}],
        [{"params": [("bias", bias)], "lr": 0.3}],
        lr=0.1,
        matrix_cls="muonh",
        matrix_kwargs={"momentum": 0.5},
        fallback_cls="adamw",
        fallback_kwargs={"adam_eps": 0.25},
    )
    for group in optimizer.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    optimizer.step()
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {
            "eff_lr/experts": 0.1069044968,
            "eff_lr/matrix": 0.0654653671,
            "eff_lr_muon": 0.15,
            "eff_lr/bias": 1.2,
            "eff_lr_adam": 1.2,
        }
    )


def test_compute_effective_lr_composite():
    model = torch.nn.Linear(3, 2)
    config = TrainConfig(
        optimizer=OptimizerConfig(
            "composite",
            lr=0.1,
            lr_mult={"bias": 3.0},
            optimizer_kwargs={
                "matrix": {"optimizer_cls": "lion"},
                "fallback": {"optimizer_cls": "lion"},
            },
        )
    )
    optimizer = build_optimizer(model, config)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    assert metric_utils.compute_effective_lr(optimizer) == pytest.approx(
        {
            "eff_lr/weight": 0.1,
            "eff_lr/bias": 0.3,
            "eff_lr_lion": math.sqrt((6 * 0.1**2 + 2 * 0.3**2) / 8),
        }
    )


def _optimizer_state_norms_after_step(matrix_cls: str, fallback_cls: str):
    matrix = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    fallback = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    matrix_kwargs = (
        {"momentum": 0.0} if matrix_cls == "muonw" else {"betas": (0.0, 0.0)}
    )
    optimizer = CompositeOptimizer(
        [matrix],
        [fallback],
        lr=1e-3,
        matrix_cls=matrix_cls,
        matrix_kwargs=matrix_kwargs,
        fallback_cls=fallback_cls,
        fallback_kwargs={"betas": (0.0, 0.0)},
    )
    assert metric_utils.compute_optimizer_state_norms(optimizer) == {}

    matrix.grad = torch.full_like(matrix, 1.5)
    fallback.grad = torch.full_like(fallback, 2.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return metric_utils.compute_optimizer_state_norms(optimizer)


def test_compute_optimizer_state_norms_adamw():
    assert _optimizer_state_norms_after_step("adamw", "adamw") == {
        "adam_momentum_norm": 5.0,
        "adam_variance_norm": math.hypot(4.5, 8.0),
    }


def test_compute_optimizer_state_norms_adamw_lion():
    assert _optimizer_state_norms_after_step("adamw", "lion") == {
        "adam_momentum_norm": 3.0,
        "adam_variance_norm": 4.5,
        "lion_momentum_norm": 4.0,
    }


def test_compute_optimizer_state_norms_muonw_adamw():
    assert _optimizer_state_norms_after_step("muonw", "adamw") == {
        "muon_momentum_norm": 3.0,
        "adam_momentum_norm": 4.0,
        "adam_variance_norm": 8.0,
    }


def test_compute_optimizer_state_norms_muonw_lion():
    assert _optimizer_state_norms_after_step("muonw", "lion") == {
        "muon_momentum_norm": 3.0,
        "lion_momentum_norm": 4.0,
    }


# ---------------------------------------------------------------------------
# Per-layer gradient norms (raw, un-prefixed keys)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_id", list(_CFG_FACTORIES))
@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
def test_grad_norms_plain_model(arch_id, impl, device):
    """One key per parameter with a grad; keys are raw names (no prefix)."""
    skip_if_unsupported(impl, device)
    model_cfg = _CFG_FACTORIES[arch_id](impl)
    model = build_model(_FakeTrainConfig(model_cfg))
    _populate_grads(model, model_cfg.vocab_size, impl)
    result = metric_utils.compute_grad_norms(model)
    assert set(result) == _expected_grad_keys(model)
    assert all(not k.startswith("grad/norm/") for k in result)
    for k, v in result.items():
        assert v >= 0 and math.isfinite(v), f"{k}={v}"


def test_grad_norms_3d_is_median_over_experts():
    """Stacked expert grads report the median per-expert norm, not the stack norm."""
    model = torch.nn.Module()
    model.expert_gate = torch.nn.Parameter(torch.zeros(5, 6, 3))
    model.expert_gate.grad = torch.randn(5, 6, 3)
    g = model.expert_gate.grad
    expected = statistics.median(g[i].norm().item() for i in range(g.shape[0]))
    result = metric_utils.compute_grad_norms(model)
    assert result["expert_gate"] == pytest.approx(expected)
    assert result["expert_gate"] != pytest.approx(g.norm().item())


def test_grad_norms_3d_excludes_unrouted_experts():
    """Zero-grad (unrouted) experts must not enter the median."""
    torch.manual_seed(0)
    g = torch.randn(6, 6, 3)  # 5 live experts once one is zeroed (odd -> exact median)
    model = torch.nn.Module()
    model.expert_gate = torch.nn.Parameter(torch.zeros(6, 6, 3))
    model.expert_gate.grad = g.clone()
    model.expert_gate.grad[2] = 0.0
    expected = statistics.median(
        g[i].norm().item() for i in range(g.shape[0]) if i != 2
    )
    assert metric_utils.compute_grad_norms(model)["expert_gate"] == pytest.approx(
        expected
    )


def test_grad_norms_3d_all_unrouted():
    """No live expert → 0, not NaN from an empty median."""
    model = torch.nn.Module()
    model.expert_gate = torch.nn.Parameter(torch.zeros(4, 6, 3))
    model.expert_gate.grad = torch.zeros(4, 6, 3)
    assert metric_utils.compute_grad_norms(model)["expert_gate"] == 0.0


@pytest.mark.parametrize("arch_id", list(_CFG_FACTORIES))
@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
def test_grad_norms_compiled_model(arch_id, impl, device):
    """Must work after torch.compile (which prepends _orig_mod.)."""
    skip_if_unsupported(impl, device)
    model_cfg = _CFG_FACTORIES[arch_id](impl)
    model = build_model(_FakeTrainConfig(model_cfg))
    is_moe = model_cfg.is_moe
    if is_moe:
        for block in model.blocks:
            block.attn = torch.compile(block.attn, backend="eager")
        compiled = model
    else:
        compiled = torch.compile(model, backend="eager")
    _populate_grads(compiled, model_cfg.vocab_size, impl)
    result = metric_utils.compute_grad_norms(compiled)
    assert set(result) == _expected_grad_keys(compiled)
    assert all(not k.startswith("_orig_mod.") for k in result)


# ---------------------------------------------------------------------------
# Per-parameter weight norms (raw, un-prefixed keys)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_id", list(_CFG_FACTORIES))
def test_weight_norms_plain_model(arch_id, device):
    """One key per float parameter; keys are raw names (no prefix)."""
    model_cfg = _CFG_FACTORIES[arch_id]("sdpa")
    model = build_model(_FakeTrainConfig(model_cfg))
    result = metric_utils.compute_weight_norms(model)
    assert set(result) == {
        n for n, p in model.named_parameters() if p.is_floating_point()
    }
    for k, v in result.items():
        assert v >= 0 and math.isfinite(v), f"{k}={v}"


def test_weight_norms_match_l2():
    """Each entry is ||p||_2."""
    model = torch.nn.Linear(4, 3)
    result = metric_utils.compute_weight_norms(model)
    assert result["weight"] == pytest.approx(model.weight.norm().item())
    assert result["bias"] == pytest.approx(model.bias.norm().item())


def test_weight_norms_3d_is_median_over_experts():
    """Stacked expert weights report the median per-expert norm, not the stack norm."""
    model = torch.nn.Module()
    model.expert_gate = torch.nn.Parameter(torch.randn(5, 6, 3))
    w = model.expert_gate.detach()
    expected = statistics.median(w[i].norm().item() for i in range(w.shape[0]))
    result = metric_utils.compute_weight_norms(model)
    assert result["expert_gate"] == pytest.approx(expected)
    assert result["expert_gate"] != pytest.approx(w.norm().item())


def test_weight_norms_compiled_model_strips_prefix():
    """Must work after torch.compile (which prepends _orig_mod.)."""
    compiled = torch.compile(torch.nn.Linear(4, 3), backend="eager")
    result = metric_utils.compute_weight_norms(compiled)
    assert set(result) == {"weight", "bias"}


# ---------------------------------------------------------------------------
# Per-2D-weight spectral metrics (SVD)
# ---------------------------------------------------------------------------


def _expected_svd_keys(model: torch.nn.Module) -> set[str]:
    """2D/3D float params, raw names, minus rope buffers and embeddings."""
    keys = set()
    for name, param in model.named_parameters():
        if param.ndim not in (2, 3) or not param.is_floating_point():
            continue
        name = name.removeprefix("_orig_mod.")
        if name.startswith("rope.") or "emb" in name:
            continue
        keys.add(name)
    return keys


def test_svd_metrics_orthogonal_is_full_rank():
    """Orthogonal matrix: all σ equal → srank=pr=n."""
    torch.manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(8, 8))  # σ all == 1
    m = metric_utils._svd_metrics(q)
    assert m["srank"] == pytest.approx(8.0, rel=1e-4)
    assert m["pr"] == pytest.approx(8.0, rel=1e-4)


def test_svd_metrics_rank_one_is_minimal():
    """Rank-1 matrix: one σ dominates → srank≈pr≈1."""
    w = torch.outer(torch.arange(1.0, 6.0), torch.arange(1.0, 4.0))
    m = metric_utils._svd_metrics(w)
    assert m["srank"] == pytest.approx(1.0, abs=1e-4)
    assert m["pr"] == pytest.approx(1.0, abs=1e-4)


def test_svd_metrics_3d_medians_over_experts():
    """Stacked (E, out, in) tensor: metrics equal the median of per-expert 2D."""
    torch.manual_seed(0)
    w = torch.randn(5, 16, 12)  # (E, out, in)
    batched = metric_utils._svd_metrics(w)
    per_expert = [metric_utils._svd_metrics(w[e]) for e in range(w.size(0))]
    assert batched["srank"] == pytest.approx(
        statistics.median(d["srank"] for d in per_expert), rel=1e-5
    )
    assert batched["pr"] == pytest.approx(
        statistics.median(d["pr"] for d in per_expert), rel=1e-5
    )


def test_svd_metrics_3d_rank_one_experts():
    """Every expert rank-1 → median srank≈pr≈1."""
    expert = torch.outer(torch.arange(1.0, 6.0), torch.arange(1.0, 4.0))
    w = expert.unsqueeze(0).expand(4, -1, -1).contiguous()  # (4, 5, 3)
    m = metric_utils._svd_metrics(w)
    assert m["srank"] == pytest.approx(1.0, abs=1e-4)
    assert m["pr"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("shape", [(4, 4), (3, 4, 4)])
def test_svd_metrics_all_zero(shape):
    """No slice carries energy → every metric 0."""
    assert metric_utils._svd_metrics(torch.zeros(shape)) == {"srank": 0.0, "pr": 0.0}


def test_svd_metrics_3d_unrouted_experts_excluded_from_median():
    """An unrouted (all-zero) expert is counted, not propagated to srank/pr."""
    torch.manual_seed(0)
    w = torch.randn(5, 16, 12)  # (E, out, in)
    holed = w.clone()
    holed[2] = 0.0
    expected = metric_utils._svd_metrics(torch.cat([w[:2], w[3:]]))  # 4 live experts
    got = metric_utils._svd_metrics(holed)
    assert got["srank"] == pytest.approx(expected["srank"], rel=1e-6)
    assert got["pr"] == pytest.approx(expected["pr"], rel=1e-6)


def test_svd_metrics_includes_moe_experts():
    """3D stacked expert weights are covered (regression: previously skipped)."""
    model = build_model(_FakeTrainConfig(_qwen3_moe_cfg("sdpa")))
    result = metric_utils.compute_weight_svd_metrics(model)
    expert_keys = [k for k in result if "expert_" in k]
    assert expert_keys, "expected MoE expert weights in SVD metrics"
    assert any(k.endswith("expert_gate") for k in expert_keys)
    assert any(k.endswith("expert_up") for k in expert_keys)
    assert any(k.endswith("expert_down") for k in expert_keys)


@pytest.mark.parametrize("arch_id", list(_CFG_FACTORIES))
def test_svd_metrics_keys_and_bounds(arch_id):
    """One entry per 2D/3D weight (no rope/embedding); metrics within bounds."""
    model_cfg = _CFG_FACTORIES[arch_id]("sdpa")
    model = build_model(_FakeTrainConfig(model_cfg))
    result = metric_utils.compute_weight_svd_metrics(model)
    assert set(result) == _expected_svd_keys(model)
    assert not any("emb" in k or k.startswith("rope.") for k in result)

    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    for name, m in result.items():
        # Matrix rank is bounded by the last two dims (leading dim of a 3D
        # expert tensor is the expert batch, not part of the matrix).
        n = min(shapes[name][-2:])
        assert 1.0 - 1e-4 <= m["srank"] <= n + 1e-4
        assert 1.0 - 1e-4 <= m["pr"] <= n + 1e-4


def test_svd_metrics_compiled_model_strips_prefix():
    """Works after torch.compile (which prepends _orig_mod.)."""
    model = build_model(_FakeTrainConfig(_qwen3_cfg("sdpa")))
    compiled = torch.compile(model, backend="eager")
    result = metric_utils.compute_weight_svd_metrics(compiled)
    assert set(result) == _expected_svd_keys(compiled)
    assert all(not k.startswith("_orig_mod.") for k in result)


# ---------------------------------------------------------------------------
# Spectral metric conditioning (normalize -> gram -> eigvalsh, svdvals fallback)
# ---------------------------------------------------------------------------

# 2D, 3D with m <= k (gram = W Wt), and 3D with m > k (gram = Wt W).
SVD_SHAPES = [(24, 32), (5, 24, 32), (5, 32, 24)]
# Scales srank/pr must survive. Below ~1e-22 an un-normalized gram underflows to
# zero, which used to be read as a rank collapse -- exactly the barely-routed
# MoE expert the metric is supposed to watch.
SVD_SCALES = [1e-38, 1e-30, 1e-22, 1e-15, 1.0, 1e15, 1e22, 1e37]
# The peak pre-scale holds unit norm across the whole float32 range, so these
# span it: a plain Frobenius divide gives NaN at 1e-22 and zero at 1e22.
SVD_UNIT_SCALES = [1e-38, 1e-22, 1.0, 1e22, 1e37]
# (sigma_max, sigma_min); the last mirrors the spread measured on a real
# barely-routed expert gradient, whose squared tail lands in float32 subnormals.
SVD_SPECTRA = [(1e0, 1e-3), (1e-4, 1e-12), (1e-8, 1e-19)]

# Worst error observed over the full grid (1.8e-7, 6.0e-7, 5.9e-7, 6.0e-7),
# each given a ~4-6x margin.
SVD_UNIT_ATOL = 8.5e-7
SVD_SCALE_ATOL = 2.8e-6
SVD_PRECISION_ATOL = 2.6e-6
SVD_FALLBACK_ATOL = 3.7e-6


def _matrix_with_spectrum(shape, hi, lo, seed=0):
    """Float32 matrix (or stack) whose singular values are log-spaced hi..lo."""
    torch.manual_seed(seed)
    *lead, m, k = shape
    n = min(m, k)
    sigma = torch.logspace(math.log10(hi), math.log10(lo), n, dtype=torch.float64)
    mats = []
    for _ in range(math.prod(lead) if lead else 1):
        u, _ = torch.linalg.qr(torch.randn(m, m, dtype=torch.float64))
        v, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64))
        s = torch.zeros(m, k, dtype=torch.float64)
        s[torch.arange(n), torch.arange(n)] = sigma
        mats.append(u @ s @ v.mT)
    w = torch.stack(mats) if lead else mats[0]
    return w.reshape(shape).float()


def _svd_oracle(weight):
    """srank/pr from a float64 SVD of the stored float32 matrix."""
    energy = torch.linalg.svdvals(weight.double()).pow(2)
    energy = energy.reshape(-1, energy.shape[-1])
    total = energy.sum(-1)
    live = total > 0
    energy, total = energy[live], total[live]
    return {
        "srank": (total / energy[:, 0]).median().item(),
        "pr": (total.pow(2) / energy.pow(2).sum(-1)).median().item(),
    }


@pytest.mark.parametrize("shape", SVD_SHAPES)
@pytest.mark.parametrize("scale", SVD_UNIT_SCALES)
def test_unit_frobenius(shape, scale):
    """Live slices come back at unit Frobenius norm in float32; zero slices stay zero."""
    w = _matrix_with_spectrum(shape, 1e0, 1e-6) * scale
    if w.ndim == 3:
        w[0] = 0.0  # an unrouted expert: 0/0 must not become NaN

    out = metric_utils._unit_frobenius(w)

    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    if w.ndim == 3:
        assert (out[0] == 0.0).all()
        norms = out[1:].flatten(1).norm(dim=1)
    else:
        norms = out.norm().reshape(1)
    assert (norms - 1.0).abs().max().item() == pytest.approx(
        0.0, abs=SVD_UNIT_ATOL, rel=0
    )


@pytest.mark.parametrize("shape", SVD_SHAPES)
@pytest.mark.parametrize("scale", SVD_SCALES)
def test_svd_metrics_scale_invariant(shape, scale):
    """srank and pr are ratios of sigma^2, so rescaling W must not move them."""
    w = _matrix_with_spectrum(shape, 1e0, 1e-6)
    expected = metric_utils._svd_metrics(w)

    got = metric_utils._svd_metrics(w * scale)

    assert got["srank"] > 0.0  # a rescale alone is not a rank collapse
    assert got["srank"] == pytest.approx(expected["srank"], abs=SVD_SCALE_ATOL, rel=0)
    assert got["pr"] == pytest.approx(expected["pr"], abs=SVD_SCALE_ATOL, rel=0)


@pytest.mark.parametrize("shape", SVD_SHAPES)
@pytest.mark.parametrize("spectrum", SVD_SPECTRA)
def test_svd_metrics_precision(shape, spectrum):
    """Match a float64 SVD oracle, including spectra whose square underflows fp32."""
    w = _matrix_with_spectrum(shape, *spectrum, seed=1)
    expected = _svd_oracle(w)

    got = metric_utils._svd_metrics(w)

    assert got["srank"] == pytest.approx(
        expected["srank"], abs=SVD_PRECISION_ATOL, rel=0
    )
    assert got["pr"] == pytest.approx(expected["pr"], abs=SVD_PRECISION_ATOL, rel=0)


@pytest.mark.parametrize("shape", SVD_SHAPES)
def test_svd_metrics_eigvalsh_fallback(shape, monkeypatch):
    """An eigvalsh convergence abort falls back to svdvals with the same answer."""
    w = _matrix_with_spectrum(shape, 1e-4, 1e-12, seed=2)
    expected = metric_utils._svd_metrics(w)

    def _abort(*args, **kwargs):
        raise RuntimeError(
            "linalg.eigh: (Batch element 0): The algorithm failed to converge"
        )

    monkeypatch.setattr(torch.linalg, "eigvalsh", _abort)
    got = metric_utils._svd_metrics(w)

    assert got["srank"] == pytest.approx(
        expected["srank"], abs=SVD_FALLBACK_ATOL, rel=0
    )
    assert got["pr"] == pytest.approx(expected["pr"], abs=SVD_FALLBACK_ATOL, rel=0)


# ---------------------------------------------------------------------------
# Parameter counts
# ---------------------------------------------------------------------------


def _gpt2_layernorm_learned_cfg(impl):
    """GPT-2-style: layernorm (weight + bias) + learned positional embedding +
    untied lm_head with bias. Exercises the norm-bias, learned-pos-emb, and
    untied-head param paths the rmsnorm+rope factories don't."""
    return ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "mha",
                "attn_kwargs": {
                    "n_heads": 2,
                    "bias": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {"bias": True, "activation_cls": "gelu"},
            }
        ],
        norm_cls="layernorm",
        pos_emb_cls="learned",
        tie_word_embeddings=False,
        lm_head_bias=True,
    )


@pytest.mark.parametrize(
    "factory",
    [*_CFG_FACTORIES.values(), _gpt2_layernorm_learned_cfg],
)
def test_count_parameters_matches_real_model(factory):
    """Analytic count_parameters reproduces the live model's param counts exactly
    for every architecture variant."""
    cfg = TrainConfig(max_seq_len=128, model=factory("sdpa"))
    model = build_model(cfg)
    c = metric_utils.count_parameters(cfg)

    real_total = sum(p.numel() for p in model.parameters())
    real_non_emb = real_total - sum(
        p.numel() for name, p in model.named_parameters() if "emb" in name
    )
    assert c["total"] == real_total
    assert c["non_emb"] == real_non_emb
    assert c["non_emb"] < c["total"]  # embeddings present

    if cfg.model.is_moe:
        assert c["active_non_emb"] < c["non_emb"]  # k experts < all experts
    else:
        assert c["active_non_emb"] == c["non_emb"]


# ---------------------------------------------------------------------------
# Eval primitives
# ---------------------------------------------------------------------------


def test_count_correct_basic():
    """argmax==labels counted; ignore_index masked out."""
    logits = torch.zeros(1, 3, 5)
    logits[0, torch.arange(3), torch.tensor([1, 2, 3])] = 10.0  # argmax = 1, 2, 3
    labels = torch.tensor([[1, 9, 3]])  # position 1 wrong (pred 2 != 9)
    correct, total = metric_utils.count_correct(logits, labels)
    assert (correct, total) == (2, 3)


def test_count_correct_ignore_and_exclude():
    """ignore_index and exclude_id both drop positions from the denominator."""
    logits = torch.zeros(1, 3, 5)
    logits[0, torch.arange(3), torch.tensor([1, 2, 3])] = 10.0
    labels = torch.tensor([[1, -100, 3]])  # middle ignored
    assert metric_utils.count_correct(logits, labels) == (2, 2)
    # exclude the EOT id (3 here) → only position 0 remains
    assert metric_utils.count_correct(logits, labels, exclude_id=3) == (1, 1)


def test_compute_statistics():
    assert metric_utils.compute_statistics([1.0, 2.0, 3.0]) == {
        "mean": 2.0,
        "median": 2.0,
        "max": 3.0,
        "min": 1.0,
    }


def test_compute_statistics_empty():
    assert metric_utils.compute_statistics([]) == {}


def test_compute_perplexity():
    assert metric_utils.compute_perplexity(0.0) == pytest.approx(1.0)
    assert metric_utils.compute_perplexity(1.0) == pytest.approx(math.e)


def test_compute_perplexity_caps_overflow():
    """Huge loss saturates to the cap instead of returning inf."""
    assert metric_utils.compute_perplexity(1e9) == 1e6


def test_compute_bits_per_byte():
    loss, tpb = 2.5, 0.4
    assert metric_utils.compute_bits_per_byte(loss, tpb) == pytest.approx(
        loss * tpb / math.log(2)
    )


# ---------------------------------------------------------------------------
# compute_flops_per_token
# ---------------------------------------------------------------------------


def test_compute_flops_per_token_dense_gpt2_mha_ungated():
    """GPT-2 style: MHA, ungated FFN with biases. Hand-computed expected values."""
    cfg = TrainConfig(max_seq_len=128)
    cfg.model = ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[{"attn_cls": "mha", "attn_kwargs": {"n_heads": 2, "bias": True}}],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {
                    "intermediate_size": 256,
                    "activation_cls": "gelu",
                    "bias": True,
                },
            }
        ],
    )
    f = metric_utils.compute_flops_per_token(cfg)
    # head_dim=32, n_kv_heads=n_heads=2 (MHA), L=2, T=128. Per-layer components:
    #   attn = qkv + o + matmul = 24768 + 8256 + 32768   (qkv has bias +192, o +64)
    #   mlp (ungated, bias) = 4*64*256 + (256+64) = 65856
    #   norm (2 LayerNorms) = 2*3*64 = 384
    # final norm = 3*64 = 192; lm_head = 2*64*256 = 32768 (no bias by default)
    attn = 24768 + 8256 + 32768
    mlp = 65856
    norm_per_layer = 384
    expected_fwd = 2 * (attn + mlp + norm_per_layer) + 192 + 32768
    # compute_flops_per_token returns the total (fwd × 3 by default)
    assert f == 3 * expected_fwd


def test_compute_flops_per_token_gqa_gated_qwen3():
    """GQA halves KV proj vs MHA; gated FFN is 6*d*d_ff (vs 4 ungated)."""
    cfg = TrainConfig(max_seq_len=128)
    cfg.model = ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2, "bias": False},
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {
                    "intermediate_size": 256,
                    "activation_cls": "swiglu",
                    "bias": False,
                },
            }
        ],
    )
    f = metric_utils.compute_flops_per_token(cfg)
    # head_dim=16. Per-layer: attn = qkv(16384) + o(8192) + matmul(32768);
    # gated mlp = 6*64*256 = 98304; norm = 2*3*64 = 384.
    attn = 16384 + 8192 + 32768
    mlp = 98304
    norm_per_layer = 384
    expected_fwd = 2 * (attn + mlp + norm_per_layer) + 192 + 2 * 64 * 256
    assert f == 3 * expected_fwd


def test_compute_flops_per_token_moe_uses_k_active():
    """MoE mlp cost = router + k active experts, NOT all N experts."""
    cfg = TrainConfig(max_seq_len=128)
    cfg.model = ModelConfig(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2}}],
        mlp=[
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "n_routed_experts": 8,
                    "aux_loss": True,
                    "aux_loss_coef": 1e-3,
                    "n_routed_experts_per_token": 2,
                    "intermediate_size": 128,
                    "activation_cls": "swiglu",
                    "bias": False,
                },
            }
        ],
    )
    f = metric_utils.compute_flops_per_token(cfg)
    # head_dim=16. attn = 16384 + 8192 + 32768; norm = 384.
    # moe mlp = router(2*64*8=1024) + k=2 gated experts (2*6*64*128=98304) = 99328.
    attn = 16384 + 8192 + 32768
    mlp_k_active = 1024 + 98304
    expected_fwd = 2 * (attn + mlp_k_active + 384) + 192 + 2 * 64 * 256
    assert f == 3 * expected_fwd
    # k-active is far cheaper than activating all N=8 experts
    mlp_all_experts = 1024 + 8 * 6 * 64 * 128
    assert mlp_k_active < mlp_all_experts // 3


def test_compute_flops_per_token_backward_multiplier():
    """Total training FLOPs = 3x forward (fwd + 2x bwd)."""
    cfg = TrainConfig(
        max_seq_len=128,
        model=ModelConfig(
            n_layers=2,
            d_model=64,
            vocab_size=256,
            attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2}}],
            mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
        ),
    )
    fwd = TransformerLM.compute_flops(cfg.model, cfg.max_seq_len)
    assert metric_utils.compute_flops_per_token(cfg) == 3 * fwd


def test_compute_flops_per_token_lm_head_bias():
    """LM head bias adds vocab_size FLOPs when lm_head_bias=True."""
    base = dict(
        n_layers=1,
        d_model=32,
        vocab_size=128,
        attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 2}}],
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
    )
    cfg_off = TrainConfig(max_seq_len=64, model=ModelConfig(**base, lm_head_bias=False))
    cfg_on = TrainConfig(max_seq_len=64, model=ModelConfig(**base, lm_head_bias=True))
    f_off = metric_utils.compute_flops_per_token(cfg_off)
    f_on = metric_utils.compute_flops_per_token(cfg_on)
    # lm_head bias adds vocab_size (128) FLOPs to fwd; total is ×3
    assert f_on - f_off == 3 * 128


def test_compute_flops_per_token_qk_norm():
    """qk_norm adds 3 * (n_heads + n_kv_heads) * head_dim per layer."""
    base = dict(
        n_layers=2,
        d_model=64,
        vocab_size=256,
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
    )
    cfg_off = TrainConfig(
        max_seq_len=128,
        model=ModelConfig(
            **base,
            attn=[
                {
                    "attn_cls": "gqa",
                    "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2, "qk_norm": False},
                }
            ],
        ),
    )
    cfg_on = TrainConfig(
        max_seq_len=128,
        model=ModelConfig(
            **base,
            attn=[
                {
                    "attn_cls": "gqa",
                    "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2, "qk_norm": True},
                }
            ],
        ),
    )
    f_off = metric_utils.compute_flops_per_token(cfg_off)
    f_on = metric_utils.compute_flops_per_token(cfg_on)
    # qk_norm adds 3*(n_heads+n_kv_heads)*head_dim per layer to fwd; total is ×3
    expected_delta = 2 * 3 * (4 + 2) * 16
    assert f_on - f_off == 3 * expected_delta


def test_compute_flops_per_token_counts_attn_res_residual():
    """attn_res adds depth-dependent residual FLOPs; standard residual adds 0."""
    from src.layers.residual import AttnResidual, StandardResidual

    base = dict(
        n_layers=4,
        d_model=64,
        vocab_size=256,
        attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2}}],
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {}}],
    )
    std = TrainConfig(max_seq_len=64, model=ModelConfig(**base))
    ar = TrainConfig(
        max_seq_len=64,
        model=ModelConfig(
            **base, residual_cls="attn_res", residual_kwargs={"seal_block_size": 2}
        ),
    )
    # per-slot residual cost: 0 for standard, 7 * n_ctx * d_model for attn_res
    assert StandardResidual.compute_flops(std.model, 64, layer_idx=3) == 0
    assert (
        AttnResidual.compute_flops(ar.model, 64, layer_idx=3) == 7 * (3 // 2 + 1) * 64
    )
    # model-level: attn_res strictly higher than standard residual
    assert metric_utils.compute_flops_per_token(
        ar
    ) > metric_utils.compute_flops_per_token(std)


# ---------------------------------------------------------------------------
# MoE load balance (MaxVio)
# ---------------------------------------------------------------------------


def test_compute_maxvio_balanced_is_zero():
    assert metric_utils.compute_maxvio(torch.tensor([5, 5, 5, 5])) == 0.0


def test_compute_maxvio_matches_formula():
    # mean 5, max 10 -> (10 - 5) / 5 = 1.0
    assert metric_utils.compute_maxvio(torch.tensor([10, 0, 5, 5])) == pytest.approx(
        1.0
    )


def test_compute_maxvio_empty_load_is_zero():
    assert metric_utils.compute_maxvio(torch.zeros(4)) == 0.0


def test_compute_moe_maxvio_per_layer_list():
    # Returns a plain per-layer list in load order; labeling/aggregation is the
    # caller's job (MetricsCollector, keyed by true model layer index).
    load = [torch.tensor([10, 0, 5, 5]), torch.tensor([5, 5, 5, 5])]  # maxvio 1.0, 0.0
    out = metric_utils.compute_moe_maxvio(load)
    assert out == [pytest.approx(1.0), pytest.approx(0.0)]


def test_compute_moe_unrouted_expert_count_per_layer_list():
    """Per-layer count of zero-load experts, in load order."""
    load = [torch.tensor([10, 0, 5, 0]), torch.tensor([5, 5, 5, 5]), torch.zeros(4)]
    assert metric_utils.compute_moe_unrouted_expert_count(load) == [2, 0, 4]
