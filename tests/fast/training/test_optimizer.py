"""Tests for src/training/optimizer.py"""

import copy

import pytest
import torch

from src.utils.config import TrainConfig, ModelConfig, OptimizerConfig
from src.model import build_model
from src.layers.attention import (
    GroupedQueryAttention,
    MultiHeadAttention,
    MultiHeadLatentAttention,
)
from src.training.optimizer import (
    AdamCMiniOptimizer,
    AdamCOptimizer,
    AdamHOptimizer,
    AdamWMiniOptimizer,
    AdamWOptimizer,
    LionOptimizer,
    MuonOptimizer,
    MuonHOptimizer,
    CompositeOptimizer,
    adjust_muon_lr,
    build_optimizer,
    build_scheduler,
    ConstantDecayScheduler,
    ConstantLRScheduler,
    CosineDecayScheduler,
)

MUON_MATRIX_CLASSES = ["muonw", "muonc", "muons", "muonh"]
ADAM_MINI_PARAM_CASES = [
    ("dense.weight", (4, 2), "row"),
    ("moe.expert_gate", (2, 2, 2), "row"),
    ("moe.expert_up", (2, 2, 2), "row"),
    ("moe.expert_down", (2, 2, 2), "row"),
    ("norm.bias", (8,), "element"),
    ("moe.expert_up_bias", (2, 4), "element"),
    ("norm.weight", (8,), "tensor"),
    ("custom.matrix", (4, 2), "row"),
    ("custom.weight", (2, 2, 2), "row"),
]

# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #


def _make_cfg(
    tie: bool = False,
    lr_mult: dict | None = None,
    matrix_optimizer_cls: str = "adamw",
    fallback_optimizer_cls: str = "adamw",
) -> TrainConfig:
    cfg = TrainConfig()
    cfg.max_seq_len = 128
    cfg.model = ModelConfig(
        d_model=64,
        n_layers=2,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2, "qk_norm": True},
            }
        ],
        tie_word_embeddings=tie,
    )
    cfg.optimizer = OptimizerConfig(
        "composite",
        lr=1e-3,
        lr_mult=lr_mult if lr_mult is not None else {"lm_head": 1.0},
        lr_scheduler_cls="cosine_decay",
        lr_scheduler_kwargs={"warmup_steps": 10, "min_lr": 1e-4},
        optimizer_kwargs={
            "matrix": {
                "optimizer_cls": matrix_optimizer_cls,
                "optimizer_kwargs": {},
            },
            "fallback": {
                "optimizer_cls": fallback_optimizer_cls,
                "optimizer_kwargs": {},
            },
        },
    )
    cfg.training.max_steps = 100
    return cfg


def _dummy_optimizer(max_lr: float):
    p = torch.nn.Parameter(torch.zeros(4))
    return torch.optim.SGD([{"params": [p], "lr": max_lr, "max_lr": max_lr}])


# --------------------------------------------------------------------------- #
# 1. LionOptimizer class                                                      #
# --------------------------------------------------------------------------- #


def test_lion_one_step_matches_reference_formula():
    """Hand-compute the Lion update for one step and compare element-wise."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 3.0]))
    g = torch.tensor([0.1, -0.4, 0.2, -0.05])
    lr, beta1, beta2, wd = 1e-3, 0.9, 0.99, 0.1

    opt = LionOptimizer([p], lr=lr, betas=(beta1, beta2), weight_decay=wd)
    p.grad = g.clone()

    # Reference: m_{t-1} = 0 initially.
    m0 = torch.zeros_like(p)
    c = beta1 * m0 + (1 - beta1) * g
    update = torch.sign(c)
    expected_p = p.detach() - lr * (update + wd * p.detach())
    expected_m = beta2 * m0 + (1 - beta2) * g

    opt.step()

    assert torch.allclose(p.detach(), expected_p, atol=1e-7)
    assert torch.allclose(opt.state[p]["exp_avg"], expected_m, atol=1e-7)


def test_lion_two_steps_use_momentum_buffer():
    """Second step must use m updated from the first step, not zero."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    lr, beta1, beta2, wd = 1e-3, 0.9, 0.99, 0.0

    opt = LionOptimizer([p], lr=lr, betas=(beta1, beta2), weight_decay=wd)

    g1 = torch.tensor([0.3, -0.7])
    p.grad = g1.clone()
    opt.step()

    g2 = torch.tensor([-0.1, 0.2])
    p.grad = g2.clone()

    # Reference after step 1: m_1 = (1 - β2) * g1.
    m_after_1 = (1 - beta2) * g1
    # Step 2: c = β1 * m_1 + (1 - β1) * g2; sign(c) gives the update direction.
    c2 = beta1 * m_after_1 + (1 - beta1) * g2
    update2 = torch.sign(c2)
    expected_p_after_2 = p.detach() - lr * update2

    opt.step()
    assert torch.allclose(p.detach(), expected_p_after_2, atol=1e-7)


def test_lion_decoupled_weight_decay_with_zero_grad():
    """With grad=0, Lion's update is purely the wd shrink (sign(0) == 0)."""
    p = torch.nn.Parameter(torch.tensor([2.0, -3.0, 1.0]))
    lr, wd = 1e-2, 0.5
    opt = LionOptimizer([p], lr=lr, betas=(0.9, 0.99), weight_decay=wd)
    p.grad = torch.zeros_like(p)

    expected = p.detach() * (1 - lr * wd)
    opt.step()
    assert torch.allclose(p.detach(), expected, atol=1e-7)


def test_lion_rejects_invalid_hyperparams():
    p = torch.nn.Parameter(torch.zeros(4))
    with pytest.raises(ValueError, match="lr must be positive"):
        LionOptimizer([p], lr=0.0)
    with pytest.raises(ValueError, match="betas"):
        LionOptimizer([p], lr=1e-3, betas=(0.9, 1.0))


def test_lion_foreach_matches_single_tensor():
    """Foreach path must produce bitwise-identical results to the per-param loop."""
    torch.manual_seed(0)
    shapes = [(4,), (3, 5), (2,), (6, 2)]
    init = [torch.randn(s) for s in shapes]

    params_a = [torch.nn.Parameter(t.clone()) for t in init]
    params_b = [torch.nn.Parameter(t.clone()) for t in init]

    opt_a = LionOptimizer(
        params_a, lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1, foreach=True
    )
    opt_b = LionOptimizer(
        params_b, lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1, foreach=False
    )

    for _ in range(5):
        torch.manual_seed(1)
        grads = [torch.randn_like(p) for p in params_a]
        for p, g in zip(params_a, grads):
            p.grad = g.clone()
        for p, g in zip(params_b, grads):
            p.grad = g.clone()
        opt_a.step()
        opt_b.step()
        for pa, pb in zip(params_a, params_b):
            assert torch.allclose(pa.detach(), pb.detach(), atol=0.0, rtol=0.0), (
                "foreach and single-tensor paths diverged"
            )


def test_lion_foreach_handles_mixed_dtype_within_group():
    """foreach groups by (device, dtype); mixed dtypes inside one param group must still work."""
    p_fp32 = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    p_fp64 = torch.nn.Parameter(torch.tensor([0.5, 3.0], dtype=torch.float64))
    opt = LionOptimizer(
        [p_fp32, p_fp64], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.0, foreach=True
    )
    p_fp32.grad = torch.tensor([0.1, -0.4])
    p_fp64.grad = torch.tensor([0.2, -0.05], dtype=torch.float64)
    opt.step()  # must not raise
    assert p_fp32.dtype == torch.float32
    assert p_fp64.dtype == torch.float64


def test_lion_state_dict_roundtrip():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
    opt = LionOptimizer([p], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.0)
    p.grad = torch.tensor([0.1, -0.2, 0.05])
    opt.step()
    p.grad = torch.tensor([-0.3, 0.4, -0.1])
    opt.step()
    state = opt.state_dict()

    p2 = torch.nn.Parameter(p.detach().clone())
    opt2 = LionOptimizer([p2], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.0)
    opt2.load_state_dict(state)

    # Subsequent step should match between original and reloaded optimizer.
    p.grad = torch.tensor([0.2, 0.1, -0.4])
    p2.grad = p.grad.clone()
    opt.step()
    opt2.step()
    assert torch.allclose(p.detach(), p2.detach(), atol=1e-7)


# --------------------------------------------------------------------------- #
# 2. build_optimizer function                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("use_corrected_weight_decay", [False, True])
def test_adamc_step_weight_decay(use_corrected_weight_decay):
    param = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    lr, max_lr, weight_decay = 1e-3, 1e-2, 0.5
    optimizer = AdamCOptimizer(
        [
            {
                "params": [param],
                "use_corrected_weight_decay": use_corrected_weight_decay,
                "max_lr": max_lr,
            }
        ],
        lr=lr,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    param.grad = torch.zeros_like(param)

    expected_decay = weight_decay * (lr / max_lr if use_corrected_weight_decay else 1.0)
    expected = param.detach() * (1 - lr * expected_decay)
    optimizer.step()

    assert torch.allclose(param.detach(), expected, atol=1e-7)
    assert optimizer.param_groups[0]["weight_decay"] == weight_decay


@pytest.mark.parametrize("group_eps", [None, 0.25])
def test_adamc_step_precision(group_eps):
    param = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    reference = torch.nn.Parameter(param.detach().clone())
    lr, weight_decay = 1e-3, 0.5
    # At peak learning rate AdamC and AdamW apply the same decay.
    group = {"params": [param], "use_corrected_weight_decay": True, "max_lr": lr}
    if group_eps is not None:
        group["adam_eps"] = group_eps
    optimizer = AdamCOptimizer(
        [group],
        lr=lr,
        adam_eps=0.125,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    expected_eps = 0.125 if group_eps is None else group_eps
    torch_optimizer = torch.optim.AdamW(
        [reference],
        lr=lr,
        eps=expected_eps,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    gradient = torch.tensor([0.25, -0.5])
    param.grad = gradient.clone()
    reference.grad = gradient.clone()

    optimizer.step()
    torch_optimizer.step()

    assert torch.equal(param, reference)
    assert optimizer.defaults["adam_eps"] == 0.125
    assert optimizer.defaults["eps"] == 0.125
    param_group = optimizer.param_groups[0]
    assert param_group["adam_eps"] == expected_eps
    assert param_group["eps"] == expected_eps
    saved_group = optimizer.state_dict()["param_groups"][0]
    assert saved_group["adam_eps"] == expected_eps
    assert saved_group["eps"] == expected_eps


def test_adamc_step_zero_lr_group():
    param = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    optimizer = AdamCOptimizer(
        [
            {
                "params": [param],
                "use_corrected_weight_decay": True,
                "lr": 0.0,
                "max_lr": 0.0,
            }
        ],
        lr=1e-3,
        weight_decay=0.5,
        foreach=False,
        fused=False,
    )
    param.grad = torch.ones_like(param)

    optimizer.step()

    assert torch.equal(param.detach(), torch.tensor([2.0, -3.0]))


@pytest.mark.parametrize("optimizer_cls", [AdamWMiniOptimizer, AdamCMiniOptimizer])
@pytest.mark.parametrize("param_case", ADAM_MINI_PARAM_CASES)
def test_adam_mini_step_precision(optimizer_cls, param_case):
    param_name, shape, second_moment = param_case
    expected = torch.tensor([1.0, -2.0, 3.0, -1.0, -1.0, 0.5, 1.0, 1.0]).reshape(shape)
    param = torch.nn.Parameter(expected.clone())
    peak_lr, eps = 0.125, 0.125
    weight_decay = 0.375 if second_moment == "row" else 0.0
    beta1, beta2 = 0.5, 0.75
    optimizer = optimizer_cls(
        [(param_name, param)],
        lr=peak_lr,
        weight_decay=weight_decay,
        betas=(beta1, beta2),
        adam_eps=eps,
    )
    first_grad = torch.tensor([1.0, -2.0, 0.0, 1.0, 3.0, -1.0, -1.0, 0.0]).reshape(
        shape
    )
    second_grad = torch.tensor([0.0, 1.0, 1.0, -2.0, 0.0, 0.0, -1.0, -2.0]).reshape(
        shape
    )
    if second_moment == "tensor":
        first_squares, second_squares = torch.tensor(17 / 8), torch.tensor(11 / 8)
    elif second_moment == "element":
        first_squares, second_squares = first_grad.square(), second_grad.square()
    else:
        reduced_shape = (*shape[:-1], 1)
        first_squares = torch.tensor([2.5, 0.5, 5.0, 0.5]).reshape(reduced_shape)
        second_squares = torch.tensor([0.5, 2.5, 0.0, 2.5]).reshape(reduced_shape)
    momentum, variance = torch.zeros_like(expected), torch.zeros_like(first_squares)
    step = 0

    for lr, gradient, squares in [
        (peak_lr, first_grad, first_squares),
        (0.0, second_grad, second_squares),
        (peak_lr / 2, None, None),
        (peak_lr / 2, first_grad, first_squares),
    ]:
        optimizer.param_groups[0]["lr"] = lr
        param.grad = gradient.clone() if gradient is not None else None
        before = param.detach().clone()
        if gradient is not None:
            step += 1
            momentum = beta1 * momentum + (1 - beta1) * gradient
            variance = beta2 * variance + (1 - beta2) * squares
            mean = momentum / (1 - beta1**step)
            rms = (variance / (1 - beta2**step)).sqrt()
            decay = weight_decay
            if optimizer_cls is AdamCMiniOptimizer:
                decay *= lr / peak_lr
            expected = expected * (1 - lr * decay) - lr * mean / (rms + eps)

        optimizer.step()
        if lr == 0.0 or gradient is None:
            assert torch.equal(param, before)
        torch.testing.assert_close(param, expected, atol=1.1e-6, rtol=0)
        state = optimizer.state[param]
        torch.testing.assert_close(state["exp_avg"], momentum, atol=0, rtol=0)
        torch.testing.assert_close(state["exp_avg_sq"], variance, atol=0, rtol=0)
        assert state["step"] == step

        if lr == 0.0:
            checkpoint = copy.deepcopy(optimizer.state_dict())
            param = torch.nn.Parameter(param.detach().clone())
            optimizer = optimizer_cls([(param_name, param)])
            optimizer.load_state_dict(checkpoint)


@pytest.mark.parametrize("matrix_cls", ["adamw-mini", "adamc-mini"])
def test_build_optimizer_adam_mini_precision(matrix_cls):
    model = torch.nn.ModuleDict(
        {
            "mha": MultiHeadAttention(8, n_heads=2, bias=True, attn_sink=True),
            "gqa": GroupedQueryAttention(
                8, n_heads=4, n_kv_heads=2, attn_gate="headwise"
            ),
            "mla": MultiHeadLatentAttention(
                8,
                n_heads=2,
                qk_nope_head_dim=2,
                qk_rope_head_dim=2,
                v_head_dim=3,
                kv_lora_rank=4,
                q_lora_rank=4,
            ),
            "token_emb": torch.nn.Embedding(5, 8),
            "lm_head": torch.nn.Linear(8, 5, bias=False),
            "norm": torch.nn.LayerNorm(8),
            "moe": torch.nn.ParameterDict(
                {"expert_up": torch.ones(2, 3, 4), "expert_up_bias": torch.ones(2, 3)}
            ),
        }
    )
    model.register_parameter("other", torch.nn.Parameter(torch.ones(2, 3)))
    cfg = TrainConfig(
        optimizer=OptimizerConfig(
            lr=0.1,
            lr_mult={"q_proj": 0.5},
            optimizer_kwargs={
                "matrix": {"optimizer_cls": matrix_cls},
                "fallback": {"optimizer_cls": "adamw-mini"},
            },
        )
    )
    optimizer = build_optimizer(model, cfg)
    for group in optimizer.param_groups:
        group["lr"] = group["max_lr"] / 2
    for name, param in model.named_parameters():
        param.detach().fill_(1)
        if param.ndim == 1 or name.endswith("bias") or name == "other":
            grad = torch.arange(1.0, param.numel() + 1).reshape_as(param)
        else:
            rows = torch.arange(1.0, param.numel() // param.size(-1) + 1)
            grad = rows.reshape(param.shape[:-1] + (1,)).expand_as(param)
        param.grad = grad.clone()
    optimizer.step()

    head_widths = {
        "mha.q_proj.weight": 4,
        "mha.k_proj.weight": 4,
        "gqa.q_proj.weight": 2,
        "gqa.k_proj.weight": 2,
        "mla.q_b_proj.weight": 4,
    }
    for name, param in model.named_parameters():
        grad = param.grad
        no_decay = param.ndim == 1 or name.endswith("bias")
        if name in head_widths:
            width = head_widths[name]
            squares = grad.reshape(-1, width, grad.size(1)).square().mean((1, 2))
            rows = squares.repeat_interleave(width).unsqueeze(1)
        elif name == "mla.kv_b_proj.weight":
            squares = torch.tensor([2.5, 9.0, 16.0, 25.0, 42.5, 64.0, 81.0, 100.0])
            rows = squares[[0, 0, 1, 2, 3, 4, 4, 5, 6, 7]].unsqueeze(1)
        elif name.endswith("bias"):
            squares = rows = grad.square()
        elif param.ndim == 1:
            squares = rows = grad.square().mean()
        else:
            squares = rows = grad.square().mean(-1, keepdim=True)
        state = optimizer.state[param]
        actual_squares = state["exp_avg_sq"]
        if name in head_widths or name == "mla.kv_b_proj.weight":
            actual_squares = actual_squares.flatten()
        torch.testing.assert_close(actual_squares, squares * 0.01, atol=4.6e-7, rtol=0)
        lr = 0.025 if "q_proj" in name else 0.05
        decay = 0.0 if no_decay else 0.1
        if matrix_cls == "adamc-mini" and name not in (
            "token_emb.weight",
            "lm_head.weight",
        ):
            decay *= 0.5
        expected = 1 - lr * decay - lr * grad / (rows.sqrt() + 1e-8)
        torch.testing.assert_close(param, expected, atol=4.2e-7, rtol=0)


def test_build_optimizer_dispatches_to_adamc():
    cfg = _make_cfg(tie=False, matrix_optimizer_cls="adamc")
    cfg.optimizer.lr = 2e-3
    cfg.optimizer.lr_mult = {"q_proj": 0.5, "lm_head": 1.0}
    cfg.model.residual_cls = "attn_res"
    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)

    assert isinstance(optimizer, CompositeOptimizer)
    assert isinstance(optimizer.matrix, AdamCOptimizer)
    assert type(optimizer.fallback) is AdamWOptimizer
    groups_by_param = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    params = dict(model.named_parameters())
    assert groups_by_param[id(params["blocks.0.attn.q_proj.weight"])][
        "use_corrected_weight_decay"
    ]
    assert groups_by_param[id(params["blocks.0.attn.q_proj.weight"])]["max_lr"] == (
        cfg.optimizer.lr * 0.5
    )
    assert not groups_by_param[id(model.token_emb.weight)]["use_corrected_weight_decay"]
    assert not groups_by_param[id(model.lm_head.weight)]["use_corrected_weight_decay"]
    assert not groups_by_param[id(params["blocks.0.norm1.weight"])][
        "use_corrected_weight_decay"
    ]
    assert groups_by_param[id(params["blocks.0.attn_res_layer.proj.weight"])][
        "use_corrected_weight_decay"
    ]


def test_build_optimizer_adamc_corrects_matrix_outside_blocks():
    model = torch.nn.Module()
    model.register_parameter("matrix", torch.nn.Parameter(torch.empty(4, 4)))
    cfg = _make_cfg(matrix_optimizer_cls="adamc")
    optimizer = build_optimizer(model, cfg)

    assert optimizer.matrix.param_groups[0]["use_corrected_weight_decay"]


def test_build_optimizer_adamc_raise_error():
    cfg = _make_cfg(tie=False, matrix_optimizer_cls="adamc")
    cfg.optimizer.optimizer_kwargs["matrix"]["optimizer_kwargs"]["max_lr"] = (
        cfg.optimizer.lr * 2
    )

    with pytest.raises(TypeError):
        build_optimizer(build_model(cfg), cfg)


def test_build_optimizer_adamc_corrects_moe_weights():
    cfg = _make_moe_cfg(False)
    cfg.optimizer = OptimizerConfig(
        "composite",
        lr=1e-3,
        optimizer_kwargs={
            "matrix": {"optimizer_cls": "adamc", "optimizer_kwargs": {}},
            "fallback": {"optimizer_cls": "adamw", "optimizer_kwargs": {}},
        },
    )
    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)
    groups_by_param = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    params = dict(model.named_parameters())

    for name, param in model.named_parameters():
        if "expert_" in name and param.ndim == 3:
            assert groups_by_param[id(param)]["use_corrected_weight_decay"]
    assert groups_by_param[id(params["blocks.0.mlp.router.gate.weight"])][
        "use_corrected_weight_decay"
    ]


def test_default_lr_mult_resolves_group_rates_untied():
    """Default {lm_head: 1.0} with untied: all params effectively at mult=1.0."""
    cfg = _make_cfg(tie=False)
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)
    assert all(group["lr"] == cfg.optimizer.lr for group in opt.param_groups)
    assert all(group["max_lr"] == group["lr"] for group in opt.param_groups)
    total = sum(len(pg["params"]) for pg in opt.param_groups)
    assert total == sum(1 for p in model.parameters() if p.requires_grad)


def test_lm_head_mult_untied_creates_lm_head_group():
    cfg = _make_cfg(tie=False, lr_mult={"lm_head": 0.3})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    lm_head_groups = [
        pg for pg in opt.param_groups if pg["lr"] == 0.3 * cfg.optimizer.lr
    ]
    assert len(lm_head_groups) == 1
    assert len(lm_head_groups[0]["params"]) == 1  # only lm_head.weight

    # The lm_head param is the correct tensor (same shape as lm_head.weight).
    lm_head_param = lm_head_groups[0]["params"][0]
    assert lm_head_param is model.lm_head.weight

    # Weight decay applied (lm_head.weight is 2D).
    assert lm_head_groups[0]["weight_decay"] == 0.1


def test_lm_head_mult_tied_is_noop():
    """In tied mode, lm_head.weight is enumerated as token_emb.weight — no lm_head group."""
    cfg = _make_cfg(tie=True, lr_mult={"lm_head": 0.3})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    # No group should have mult=0.3 since no param name contains 'lm_head'
    # when the param is enumerated under token_emb.weight.
    assert all(pg["lr"] == cfg.optimizer.lr for pg in opt.param_groups)


def test_regex_pattern_matches_multiple_params():
    """A regex like 'bias' should catch every param whose name contains 'bias'."""
    cfg = _make_cfg(tie=False, lr_mult={"bias": 0.5})
    # Enable some biases so we have params matching.
    cfg.model.attn[0]["attn_kwargs"]["bias"] = True
    cfg.model.mlp[0]["mlp_kwargs"]["bias"] = True
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    bias_groups = [pg for pg in opt.param_groups if pg["lr"] == 0.5 * cfg.optimizer.lr]
    assert len(bias_groups) >= 1
    bias_params = [p for pg in bias_groups for p in pg["params"]]

    expected = [
        p for n, p in model.named_parameters() if "bias" in n and p.requires_grad
    ]
    assert len(bias_params) == len(expected)
    assert {id(p) for p in bias_params} == {id(p) for p in expected}


def test_first_pattern_wins_on_overlap():
    """If two patterns can match a param, the first one in insertion order wins."""
    cfg = _make_cfg(tie=False, lr_mult={"lm_head": 0.3, "head": 0.1})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    # lm_head.weight should match 'lm_head' (first), not 'head'.
    matched = [
        group for group in opt.param_groups if group["lr"] == 0.3 * cfg.optimizer.lr
    ]
    assert len(matched) == 1
    assert len(matched[0]["params"]) == 1
    assert matched[0]["params"][0] is model.lm_head.weight


def test_unmatched_params_get_default_mult():
    cfg = _make_cfg(tie=False, lr_mult={"lm_head": 0.3})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    default_groups = [pg for pg in opt.param_groups if pg["lr"] == cfg.optimizer.lr]
    lm_head_groups = [
        pg for pg in opt.param_groups if pg["lr"] == 0.3 * cfg.optimizer.lr
    ]

    n_default = sum(len(pg["params"]) for pg in default_groups)
    n_lm_head = sum(len(pg["params"]) for pg in lm_head_groups)
    total = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_default + n_lm_head == total


def test_standard_decay_rule_within_matched_group():
    """A prefix like 'blocks\\.0' should split into decay and no_decay sub-groups."""
    cfg = _make_cfg(tie=False, lr_mult={r"blocks\.0": 2.0})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    matched = [pg for pg in opt.param_groups if pg["lr"] == 2.0 * cfg.optimizer.lr]
    assert len(matched) == 2  # one decay group, one no_decay group
    wds = {pg["weight_decay"] for pg in matched}
    assert wds == {0.0, 0.1}

    # Every param in these groups comes from blocks.0.*
    for pg in matched:
        for p in pg["params"]:
            matching_names = [n for n, q in model.named_parameters() if q is p]
            assert any(n.startswith("blocks.0.") for n in matching_names)


def test_all_params_covered_exactly_once():
    """Every trainable parameter ends up in exactly one group."""
    cfg = _make_cfg(tie=False, lr_mult={"lm_head": 0.3, "token_emb": 0.5})
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)

    seen = []
    for pg in opt.param_groups:
        seen.extend(id(p) for p in pg["params"])
    trainable = [id(p) for p in model.parameters() if p.requires_grad]
    assert sorted(seen) == sorted(trainable)
    assert len(seen) == len(set(seen))  # no duplicates


def test_build_optimizer():
    cfg = _make_cfg(matrix_optimizer_cls="lion", fallback_optimizer_cls="lion")
    for role in ("matrix", "fallback"):
        cfg.optimizer.optimizer_kwargs[role]["optimizer_kwargs"]["weight_decay"] = 0.3
    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)
    assert isinstance(optimizer, CompositeOptimizer)
    assert isinstance(optimizer.matrix, LionOptimizer)
    assert isinstance(optimizer.fallback, LionOptimizer)
    for group in optimizer.param_groups:
        assert "head_layout" not in group
        for name, param in zip(group["param_names"], group["params"], strict=True):
            assert model.get_parameter(name) is param
    groups_by_param = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    assert groups_by_param[id(model.lm_head.weight)]["weight_decay"] == 0.3
    assert groups_by_param[id(model.blocks[0].norm1.weight)]["weight_decay"] == 0.0


@pytest.mark.parametrize("matrix_cls", MUON_MATRIX_CLASSES)
def test_build_optimizer_composite_nested_kwargs(matrix_cls):
    cfg = _make_cfg(tie=False)
    cfg.optimizer.optimizer_kwargs.update(
        {
            "matrix": {
                "optimizer_cls": matrix_cls,
                "optimizer_kwargs": {
                    "momentum": 0.8,
                    "nesterov": False,
                    "ns_steps": 3,
                    "adjust_lr_fn": "original",
                    "muon_eps": 1e-7,
                },
            },
            "fallback": {
                "optimizer_cls": "adamw",
                "optimizer_kwargs": {
                    "betas": (0.8, 0.9),
                    "adam_eps": 1e-7,
                    "fused": False,
                },
            },
        }
    )
    opt = build_optimizer(build_model(cfg), cfg)

    assert opt.matrix.param_groups[0]["momentum"] == 0.8
    assert not opt.matrix.param_groups[0]["nesterov"]
    assert opt.matrix.param_groups[0]["ns_steps"] == 3
    assert opt.matrix.param_groups[0]["adjust_lr_fn"] == "original"
    assert opt.matrix.param_groups[0]["muon_eps"] == 1e-7
    head_weights = {
        name
        for group in opt.matrix.param_groups
        if group.get("head_layout")
        for name in group["param_names"]
    }
    assert head_weights == {
        f"blocks.{layer}.attn.{projection}.weight"
        for layer in range(cfg.model.n_layers)
        for projection in ("q_proj", "k_proj")
    }
    assert ("hyperball_eps" in opt.matrix.defaults) == (matrix_cls == "muonh")
    assert opt.fallback.defaults["betas"] == (0.8, 0.9)
    assert opt.fallback.defaults["adam_eps"] == 1e-7
    assert opt.fallback.defaults["fused"] is False


COMPOSITE_MATRIX_CASES = [
    (
        "muons",
        {
            "block.proj.weight",
            "block.experts",
            "emb.weight",
            "lm_head.weight",
            "router.weight",
        },
    ),
    ("muonw", {"block.proj.weight", "block.experts", "router.weight"}),
    ("muonc", {"block.proj.weight", "block.experts", "router.weight"}),
    ("muonh", {"block.proj.weight", "block.experts", "router.weight"}),
    ("adamh", {"block.proj.weight", "block.experts", "router.weight"}),
    ("lion", {"block.proj.weight", "block.experts", "router.weight"}),
    ("adamw", {"block.proj.weight", "block.experts", "router.weight"}),
    ("adamc", {"block.proj.weight", "block.experts", "router.weight"}),
]


@pytest.mark.parametrize("case", COMPOSITE_MATRIX_CASES)
def test_build_optimizer_composite_matrix_optimizer(case):
    matrix_cls, expected = case
    cfg = TrainConfig(
        optimizer=OptimizerConfig(
            "composite",
            optimizer_kwargs={
                "matrix": {"optimizer_cls": matrix_cls},
                "fallback": {"optimizer_cls": "lion"},
            },
        )
    )
    model = torch.nn.Module()
    model.block = torch.nn.Module()
    model.block.proj = torch.nn.Linear(3, 2)
    model.block.experts = torch.nn.Parameter(torch.ones(2, 3, 4))
    model.emb = torch.nn.Embedding(2, 3)
    model.lm_head = torch.nn.Linear(3, 2, bias=False)
    model.router = torch.nn.Linear(3, 2, bias=False)
    model.matrix_bias = torch.nn.Parameter(torch.ones(2, 3))
    model.frozen = torch.nn.Parameter(torch.ones(2, 3), requires_grad=False)
    optimizer = build_optimizer(model, cfg)
    assert optimizer.matrix_optimizer_cls is type(optimizer.matrix)
    assert optimizer.fallback_optimizer_cls is type(optimizer.fallback)
    for child, names in (
        (optimizer.matrix, expected),
        (
            optimizer.fallback,
            set(dict(model.named_parameters())) - expected - {"frozen"},
        ),
    ):
        assert {
            name
            for group in child.param_groups
            for name in group.get("param_names", [])
        } == names


def _assert_muon_per_head_precision(
    model, matrix_cls, qk_per_head, v_per_head, split_weight
):
    cfg = _make_cfg(
        matrix_optimizer_cls=matrix_cls, lr_mult={"q(_b)?_proj": 0.5, "kv_b_proj": 0.75}
    )
    options = cfg.optimizer.optimizer_kwargs["matrix"]["optimizer_kwargs"]
    options.update(weight_decay=0.4, ns_steps=2, qk_per_head=False, v_per_head=False)
    cfg.optimizer.optimizer_kwargs["fallback"]["optimizer_kwargs"]["fused"] = False
    reference_cfg = copy.deepcopy(cfg)
    options.update(
        qk_per_head=qk_per_head, v_per_head=v_per_head, ns_max_batch_elems=64
    )
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    reference_model = torch.nn.ParameterDict()
    reference_parts = {}
    for name, param in model.named_parameters():
        reference_parts[name] = []
        for index, part in enumerate(split_weight(name, param.detach())):
            reference = torch.nn.Parameter(part.contiguous().clone())
            reference_model[f"{name.replace('.', '_')}_{index}"] = reference
            reference_parts[name].append(reference)

    reference_optimizer = build_optimizer(reference_model, reference_cfg)
    reference_scheduler = build_scheduler(reference_optimizer, reference_cfg)

    for _ in range(3):
        scheduler.step()
        reference_scheduler.step()
        for name, param in model.named_parameters():
            param.grad = torch.randn_like(param)
            for reference, grad in zip(
                reference_parts[name], split_weight(name, param.grad), strict=True
            ):
                reference.grad = grad.contiguous()
        optimizer.step()
        reference_optimizer.step()
        for name, param in model.named_parameters():
            for part, reference in zip(
                split_weight(name, param), reference_parts[name], strict=True
            ):
                torch.testing.assert_close(part, reference, atol=0, rtol=0)


@pytest.mark.parametrize("matrix_cls", MUON_MATRIX_CLASSES)
@pytest.mark.parametrize("qk_per_head", [False, True])
@pytest.mark.parametrize("v_per_head", [False, True])
def test_build_optimizer_gqa_per_head_precision(matrix_cls, qk_per_head, v_per_head):
    torch.manual_seed(23)
    model = torch.nn.ModuleDict(
        {
            "mha": MultiHeadAttention(16, n_heads=2),
            "gqa": GroupedQueryAttention(16, n_heads=4, n_kv_heads=2, bias=True),
        }
    )

    def split_weight(name, tensor):
        attention, _, projection = name.partition(".")
        if (qk_per_head and projection in ("q_proj.weight", "k_proj.weight")) or (
            v_per_head and projection == "v_proj.weight"
        ):
            if attention == "mha":
                return [tensor.reshape(2, 8, 16)]
            if projection == "q_proj.weight":
                return [tensor.reshape(4, 4, 16)]
            return [tensor.reshape(2, 4, 16)]
        return [tensor]

    _assert_muon_per_head_precision(
        model, matrix_cls, qk_per_head, v_per_head, split_weight
    )


@pytest.mark.parametrize("matrix_cls", MUON_MATRIX_CLASSES)
@pytest.mark.parametrize("qk_per_head", [False, True])
@pytest.mark.parametrize("v_per_head", [False, True])
def test_build_optimizer_mla_per_head_precision(matrix_cls, qk_per_head, v_per_head):
    torch.manual_seed(23)
    mla_kwargs = {
        "d_model": 16,
        "n_heads": 4,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 6,
        "kv_lora_rank": 5,
        "bias": True,
    }
    model = torch.nn.ModuleDict(
        {
            "mla": MultiHeadLatentAttention(**mla_kwargs),
            "compressed": MultiHeadLatentAttention(**mla_kwargs, q_lora_rank=7),
        }
    )

    def split_weight(name, tensor):
        if (qk_per_head or v_per_head) and name.endswith("kv_b_proj.weight"):
            keys, values = tensor.reshape(4, 10, 5).split([4, 6], dim=1)
            return [
                keys if qk_per_head else keys.reshape(16, 5),
                values if v_per_head else values.reshape(24, 5),
            ]
        if qk_per_head and name == "mla.q_proj.weight":
            return [tensor.reshape(4, 8, 16)]
        if qk_per_head and name == "compressed.q_b_proj.weight":
            return [tensor.reshape(4, 8, 7)]
        return [tensor]

    _assert_muon_per_head_precision(
        model, matrix_cls, qk_per_head, v_per_head, split_weight
    )


@pytest.mark.parametrize(
    "change", ["matrix_cls", "fallback_cls", "qk_per_head", "v_per_head", "head_count"]
)
def test_compositeoptimizer_load_state_dict_raise_error(change):
    def setup(n_heads, matrix_cls, fallback_cls, qk_per_head, v_per_head=False):
        model = MultiHeadAttention(16, n_heads=n_heads)
        cfg = _make_cfg(
            matrix_optimizer_cls=matrix_cls, fallback_optimizer_cls=fallback_cls
        )
        cfg.optimizer.optimizer_kwargs["matrix"]["optimizer_kwargs"].update(
            qk_per_head=qk_per_head, v_per_head=v_per_head
        )
        return model, build_optimizer(model, cfg)

    model, optimizer = setup(
        2,
        "muonw",
        "adamw",
        change in ("qk_per_head", "v_per_head", "head_count"),
        change == "v_per_head",
    )
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    restored_model, restored = setup(
        4 if change == "head_count" else 2,
        "muons" if change == "matrix_cls" else "muonw",
        "lion" if change == "fallback_cls" else "adamw",
        change in ("v_per_head", "head_count"),
    )
    restored_model.load_state_dict(model.state_dict())
    with pytest.raises(ValueError):
        restored.load_state_dict(optimizer.state_dict())
    assert not restored.state


@pytest.mark.parametrize(
    "case",
    ["overlap", "invalid_matrix", "adamh_fallback", "adamc_fallback", "vector"],
)
def test_compositeoptimizer_raise_error(case):
    matrix = torch.nn.Parameter(torch.ones(3) if case == "vector" else torch.ones(2, 3))
    fallback = matrix if case == "overlap" else torch.nn.Parameter(torch.ones(3))
    fallback_cls = (
        case.removesuffix("_fallback") if case.endswith("_fallback") else "adamw"
    )
    with pytest.raises(ValueError):
        CompositeOptimizer(
            [matrix],
            [fallback],
            lr=1e-3,
            matrix_cls="invalid" if case == "invalid_matrix" else "adamh",
            fallback_cls=fallback_cls,
        )


def test_compositeoptimizer_step_closure():
    matrix = torch.nn.Parameter(torch.ones(2, 3))
    bias = torch.nn.Parameter(torch.ones(3))
    optimizer = CompositeOptimizer(
        [matrix],
        [bias],
        lr=1e-3,
        matrix_kwargs={"weight_decay": 0.0},
        fallback_kwargs={"fused": False, "weight_decay": 0.0},
    )
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        loss = matrix.square().sum() + bias.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert calls == 1
    assert loss.item() == 9.0
    assert not torch.equal(matrix, torch.ones_like(matrix))
    assert not torch.equal(bias, torch.ones_like(bias))


@pytest.mark.parametrize("fallback_cls", ["adamw", "adamw-mini", "lion"])
def test_build_optimizer_composite_fallback(fallback_cls):
    model = torch.nn.Module()
    model.attn = torch.nn.Linear(2, 2)
    model.mlp = torch.nn.Linear(2, 2)
    model.router = torch.nn.Linear(2, 2, bias=False)
    model.token_emb = torch.nn.Embedding(3, 2)
    model.lm_head = torch.nn.Linear(2, 3, bias=False)
    fallback_kwargs = {"weight_decay": 0.4}
    if fallback_cls == "adamw":
        fallback_kwargs["fused"] = False
    cfg = TrainConfig(
        optimizer=OptimizerConfig(
            "composite",
            lr=0.2,
            lr_scheduler_kwargs={"warmup_steps": 2},
            optimizer_kwargs={
                "matrix": {"optimizer_cls": "adamh"},
                "fallback": {
                    "optimizer_cls": fallback_cls,
                    "optimizer_kwargs": fallback_kwargs,
                },
            },
        )
    )
    optimizer = build_optimizer(model, cfg)
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(1)
            param.grad = torch.zeros_like(param)
    build_scheduler(optimizer, cfg).step()
    optimizer.step()
    for param, expected in (
        (model.mlp.bias, 1.0),
        (model.token_emb.weight, 0.96),
        (model.lm_head.weight, 0.96),
        (model.router.weight, 1.0),
    ):
        assert torch.equal(param, torch.full_like(param, expected))
    assert "radius" in optimizer.matrix.state[model.attn.weight]
    assert "radius" in optimizer.matrix.state[model.mlp.weight]
    for param in (model.token_emb.weight, model.lm_head.weight):
        assert param in optimizer.fallback.state
        assert "radius" not in optimizer.fallback.state[param]
        if fallback_cls == "adamw-mini":
            assert optimizer.fallback.state[param]["exp_avg_sq"].shape == (3, 1)
    assert "radius" in optimizer.matrix.state[model.router.weight]


def _make_moe_cfg(tie: bool) -> TrainConfig:
    cfg = _make_cfg(tie=tie)
    cfg.model = ModelConfig(
        d_model=cfg.model.d_model,
        n_layers=cfg.model.n_layers,
        vocab_size=cfg.model.vocab_size,
        attn=[
            {
                "attn_cls": cfg.model.attn[0]["attn_cls"],
                "attn_kwargs": dict(cfg.model.attn[0]["attn_kwargs"]),
            }
        ],
        tie_word_embeddings=cfg.model.tie_word_embeddings,
        pos_emb_cls="learned",
        mlp=[
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "n_routed_experts": 4,
                    "aux_loss": True,
                    "aux_loss_coef": 1e-3,
                    "n_routed_experts_per_token": 2,
                    "n_shared_experts": 1,
                    "intermediate_size": 32,
                    "activation_cls": "swiglu",
                    "bias": True,
                },
            }
        ],
    )
    return cfg


@pytest.mark.parametrize("matrix_cls", ["muonw", "muonc", "muons", "muonh", "adamh"])
@pytest.mark.parametrize("fallback_cls", ["adamw", "lion"])
@pytest.mark.parametrize("lr_mult", [0.0, 0.5])
@pytest.mark.parametrize("tie", [False, True])
def test_build_optimizer_composite_groups(matrix_cls, fallback_cls, lr_mult, tie):
    cfg = _make_moe_cfg(tie)
    fallback_kwargs = {"weight_decay": 0.3}
    if fallback_cls != "lion":
        fallback_kwargs["fused"] = False
    matrix_kwargs = {"weight_decay": 0.4}
    cfg.optimizer = OptimizerConfig(
        "composite",
        lr=cfg.optimizer.lr,
        lr_mult={"router": lr_mult, "q_proj": lr_mult, "expert_": lr_mult},
        optimizer_kwargs={
            "matrix": {
                "optimizer_cls": matrix_cls,
                "optimizer_kwargs": matrix_kwargs,
            },
            "fallback": {
                "optimizer_cls": fallback_cls,
                "optimizer_kwargs": fallback_kwargs,
            },
        },
    )
    model = build_model(cfg)
    model.matrix_bias = torch.nn.Parameter(torch.ones(2, 3))
    model.matrix_ln = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = build_optimizer(model, cfg)

    groups_by_param = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    matrix_ids = {
        id(param)
        for group in optimizer.matrix.param_groups
        for param in group["params"]
    }
    fallback_ids = {
        id(param)
        for group in optimizer.fallback.param_groups
        for param in group["params"]
    }
    params = dict(model.named_parameters())
    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    assert matrix_ids | fallback_ids == trainable_ids
    assert not matrix_ids & fallback_ids

    q_proj = params["blocks.0.attn.q_proj.weight"]
    router = params["blocks.0.mlp.router.gate.weight"]
    assert id(q_proj) in matrix_ids
    assert groups_by_param[id(q_proj)]["lr"] == cfg.optimizer.lr * lr_mult
    assert groups_by_param[id(q_proj)]["max_lr"] == cfg.optimizer.lr * lr_mult
    for projection in ("gate_proj", "up_proj"):
        shared = params[f"blocks.0.mlp.shared_expert.{projection}.weight"]
        assert id(shared) in matrix_ids

    expert_biases = [
        param
        for name, param in params.items()
        if name.startswith("blocks.") and "expert_" in name and name.endswith("_bias")
    ]
    assert len(expert_biases) == 6

    all_matrix_weights = {
        id(param)
        for name, param in model.named_parameters()
        if param.requires_grad and param.ndim >= 2 and "bias" not in name
    }
    special = (
        model.token_emb.weight,
        model.lm_head.weight,
        model.pos_emb.embedding.weight,
    )
    if matrix_cls == "muons":
        assert matrix_ids == all_matrix_weights
        assert all(id(param) in matrix_ids for param in special)
    else:
        assert all(id(param) in fallback_ids for param in special)
        assert id(router) in matrix_ids
    assert all(id(param) in fallback_ids for param in expert_biases)
    assert id(model.matrix_bias) in fallback_ids
    assert id(model.matrix_ln) in matrix_ids

    matrix_decay = 0.0 if matrix_cls in ("muonh", "adamh") else 0.4
    assert groups_by_param[id(q_proj)]["weight_decay"] == matrix_decay
    assert groups_by_param[id(model.matrix_ln)]["weight_decay"] == matrix_decay
    assert groups_by_param[id(model.ln_f.weight)]["weight_decay"] == 0.0
    for param in special:
        expected_decay = matrix_decay if matrix_cls == "muons" else 0.3
        assert groups_by_param[id(param)]["weight_decay"] == expected_decay
    assert groups_by_param[id(router)]["weight_decay"] == matrix_decay
    assert groups_by_param[id(q_proj)]["use_corrected_weight_decay"] == (
        matrix_cls == "muonc"
    )
    assert groups_by_param[id(router)]["use_corrected_weight_decay"] == (
        matrix_cls == "muonc"
    )

    build_scheduler(optimizer, cfg).step()
    expected = {}
    for group in optimizer.param_groups:
        lr = group["lr"]
        decay = group["weight_decay"]
        if group["use_corrected_weight_decay"] and lr != 0.0:
            decay *= lr / group["max_lr"]
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
            expected[id(param)] = param.detach() * (1 - lr * decay)
    optimizer.step()
    for param in model.parameters():
        assert torch.equal(param, expected[id(param)])


def test_adjust_muon_lr():
    assert adjust_muon_lr(1.0, "original", 16, 4) == 2.0
    assert adjust_muon_lr(1.0, "match_rms_adamw", 16, 4) == 0.8


@pytest.mark.parametrize("adjust_lr_fn", [None, "none", "unknown"])
def test_adjust_muon_lr_raise_error(adjust_lr_fn):
    with pytest.raises(ValueError):
        adjust_muon_lr(1.0, adjust_lr_fn, 16, 4)


def test_muon_2d_matches_torch_reference():
    """On a 2D weight, MuonOptimizer must match torch.optim.Muon step-for-step."""
    torch.manual_seed(0)
    init = torch.randn(8, 5)
    hp = dict(
        lr=1e-2,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    p_ref = torch.nn.Parameter(init.clone())
    p_mine = torch.nn.Parameter(init.clone())
    ref = torch.optim.Muon([p_ref], eps=1e-7, **hp)
    mine = MuonOptimizer([p_mine], muon_eps=1e-7, **hp)

    for _ in range(4):
        torch.manual_seed(1)
        g = torch.randn_like(init)
        p_ref.grad = g.clone()
        p_mine.grad = g.clone()
        ref.step()
        mine.step()
        # bf16 Newton-Schulz: identical math, allow tiny fp tolerance.
        assert torch.allclose(p_mine.detach(), p_ref.detach(), atol=1e-5, rtol=1e-4)


def test_muon_batched_matches_per_expert_loop():
    """A 3D (E, out, in) stack updated by MuonOptimizer must equal running
    torch.optim.Muon independently on each expert's 2D slice."""
    torch.manual_seed(0)
    E, out, inn = 4, 8, 5
    stack_init = torch.randn(E, out, inn)
    hp = dict(
        lr=1e-2,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    stacked = torch.nn.Parameter(stack_init.clone())
    slices = [torch.nn.Parameter(stack_init[e].clone()) for e in range(E)]
    opt_stacked = MuonOptimizer(
        [stacked], muon_eps=1e-7, ns_max_batch_elems=3 * out * inn, **hp
    )
    opt_slices = torch.optim.Muon(slices, eps=1e-7, **hp)

    for _ in range(3):
        torch.manual_seed(1)
        g = torch.randn_like(stack_init)
        stacked.grad = g.clone()
        for e in range(E):
            slices[e].grad = g[e].clone()
        opt_stacked.step()
        opt_slices.step()
        for e in range(E):
            assert torch.allclose(
                stacked.detach()[e], slices[e].detach(), atol=1e-5, rtol=1e-4
            ), f"expert {e} diverged from per-slice Muon"


def test_muon_same_shape_params_match_per_param_loop():
    """Multiple same-shaped 2D params in one group are bucketed into a single
    batched Newton-Schulz call; the result must equal stepping each param with
    its own MuonOptimizer (i.e. the batching is numerically transparent)."""
    torch.manual_seed(0)
    shape = (8, 5)
    n_params = 3
    inits = [torch.randn(*shape) for _ in range(n_params)]
    hp = dict(
        lr=1e-2,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        muon_eps=1e-7,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    batched = [torch.nn.Parameter(w.clone()) for w in inits]
    singles = [torch.nn.Parameter(w.clone()) for w in inits]
    opt_batched = MuonOptimizer(batched, **hp)  # all in one group -> one bucket
    opt_singles = [MuonOptimizer([p], **hp) for p in singles]

    for _ in range(3):
        torch.manual_seed(1)
        grads = [torch.randn(*shape) for _ in range(n_params)]
        for i in range(n_params):
            batched[i].grad = grads[i].clone()
            singles[i].grad = grads[i].clone()
        opt_batched.step()
        for opt in opt_singles:
            opt.step()
        for i in range(n_params):
            assert torch.allclose(
                batched[i].detach(), singles[i].detach(), atol=0.0, rtol=0.0
            ), f"param {i} diverged from per-param Muon"


def test_muon_mixed_shapes_one_group_all_update():
    """A group holding several distinct shapes (and a 3D expert stack) buckets
    correctly and updates every param."""
    torch.manual_seed(0)
    shapes = [(8, 5), (8, 5), (6, 6), (4, 8, 5)]  # two share a shape; one 3D
    params = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    before = [p.detach().clone() for p in params]
    opt = MuonOptimizer(params, lr=1e-2, ns_steps=3)
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    for i, p in enumerate(params):
        assert not torch.allclose(p.detach(), before[i]), f"param {i} did not update"


def test_muon_rejects_1d_param():
    p = torch.nn.Parameter(torch.zeros(4))
    with pytest.raises(ValueError, match="ndim>=2"):
        MuonOptimizer([p], lr=1e-3)


def _assert_hyperball_step(optimizer, param, initial, update, lr, hyperball_eps):
    radius = initial.norm(dim=(-2, -1), keepdim=True)
    direction = update / update.norm(dim=(-2, -1), keepdim=True).clamp_min(
        hyperball_eps
    )
    unprojected = initial - lr * radius * direction
    unprojected_norm = unprojected.norm(dim=(-2, -1), keepdim=True)
    projected = radius * unprojected / unprojected_norm.clamp_min(hyperball_eps)
    assert torch.equal(param, projected)
    assert not torch.equal(param, initial)
    assert torch.equal(optimizer.state[param]["radius"], radius)
    torch.testing.assert_close(
        param.norm(dim=(-2, -1), keepdim=True), radius, atol=5.8e-6, rtol=0
    )


def test_muonhoptimizer_step_precision():
    hyperball_eps = 0.5
    muon_eps = 8.0
    initial = torch.arange(1.0, 13.0).reshape(2, 2, 3) / 8
    param = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer(
        [param],
        lr=0.1,
        momentum=0.0,
        ns_steps=0,
        muon_eps=muon_eps,
        hyperball_eps=hyperball_eps,
    )
    param.grad = torch.ones_like(param)

    optimizer.step()

    # Zero iterations isolate Muon's input normalization.
    grad = param.grad.bfloat16()
    update = grad / grad.norm(dim=(-2, -1), keepdim=True).clamp_min(muon_eps)
    _assert_hyperball_step(
        optimizer, param, initial, update.float(), 0.1, hyperball_eps
    )


def test_muonhoptimizer_step_noop():
    initial = torch.ones(2, 3)
    param = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer([param], lr=0.0, momentum=0.0)
    param.grad = torch.ones_like(param)
    optimizer.step()

    assert torch.equal(param, initial)
    assert torch.equal(optimizer.state[param]["momentum_buffer"], param.grad)
    assert "radius" in optimizer.state[param]


def test_muonhoptimizer_state_dict_roundtrip():
    torch.manual_seed(10)
    param = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.bfloat16))
    optimizer = MuonHOptimizer([param], lr=0.07, muon_eps=1e-6, hyperball_eps=1e-9)
    param.grad = torch.randn_like(param)
    optimizer.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    for state in checkpoint["state"].values():
        state["radius"] = state["radius"].cpu()

    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = MuonHOptimizer([restored_param], lr=0.07)
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["muon_eps"] == 1e-6
    assert restored.param_groups[0]["hyperball_eps"] == 1e-9
    radius = restored.state[restored_param]["radius"]
    assert radius.dtype == torch.float32
    assert radius.device == restored_param.device
    assert torch.equal(radius, optimizer.state[param]["radius"])

    param.grad = torch.randn_like(param)
    restored_param.grad = param.grad.clone()
    optimizer.step()
    restored.step()
    assert torch.equal(param, restored_param)


def test_muonhoptimizer_add_param_group():
    initial = torch.arange(1.0, 7.0).reshape(2, 3)
    projection = torch.nn.Parameter(initial.clone())
    added = torch.nn.Parameter(initial.clone())
    lm_head = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer([("proj.weight", projection)], lr=0.1, weight_decay=0.7)
    optimizer.add_param_group(
        {
            "params": [("added.weight", added), ("lm_head.weight", lm_head)],
            "weight_decay": 0.2,
            "adjust_lr_fn": "match_rms_adamw",
        }
    )

    assert optimizer.defaults["weight_decay"] == 0.7
    assert optimizer.defaults["adjust_lr_fn"] == "original"
    original_group, added_group = optimizer.param_groups
    assert original_group["weight_decay"] == 0.0
    assert original_group["adjust_lr_fn"] == "original"
    assert added_group["weight_decay"] == 0.2
    assert added_group["adjust_lr_fn"] == "match_rms_adamw"

    for param in (projection, added, lm_head):
        param.grad = torch.ones_like(param)
    optimizer.step()
    assert not torch.equal(projection, initial)
    assert torch.equal(added, projection)
    assert torch.equal(lm_head, projection)
    radius = initial.norm(dim=(-2, -1), keepdim=True)
    for param in (projection, added, lm_head):
        assert torch.equal(optimizer.state[param]["radius"], radius)


def test_adamhoptimizer_step_precision():
    hyperball_eps = 0.5
    adam_eps = 1e-8
    initial = torch.tensor([[1.0, 2.0], [-2.0, 1.0]])
    projection = torch.nn.Parameter(initial.clone())
    lr, weight_decay = 0.1, 0.5
    optimizer = AdamHOptimizer(
        [("proj.weight", projection)],
        lr=lr,
        betas=(0.0, 0.0),
        weight_decay=weight_decay,
        adam_eps=adam_eps,
        hyperball_eps=hyperball_eps,
    )
    projection.grad = torch.tensor([[0.25, -0.5], [0.125, 1.0]])

    optimizer.step()

    update = projection.grad / (projection.grad.abs() + adam_eps)
    _assert_hyperball_step(optimizer, projection, initial, update, lr, hyperball_eps)
    assert optimizer.defaults["weight_decay"] == weight_decay
    assert optimizer.param_groups[0]["weight_decay"] == 0.0


def test_adamhoptimizer_step_noop():
    initial = torch.ones(2, 3)
    param = torch.nn.Parameter(initial.clone())
    optimizer = AdamHOptimizer([param], lr=0.0, betas=(0.0, 0.0))
    param.grad = torch.ones_like(param)
    optimizer.step()

    assert torch.equal(param, initial)
    assert optimizer.state[param]["step"] == 1
    assert torch.equal(optimizer.state[param]["exp_avg"], param.grad)
    assert "radius" in optimizer.state[param]


def test_adamhoptimizer_state_dict_roundtrip():
    torch.manual_seed(73)
    param = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.bfloat16))
    optimizer = AdamHOptimizer([param], lr=0.09, adam_eps=1e-6, hyperball_eps=1e-9)
    param.grad = torch.randn_like(param)
    optimizer.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    for state in checkpoint["state"].values():
        for key in ("exp_avg", "exp_avg_sq", "radius"):
            state[key] = state[key].cpu()

    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = AdamHOptimizer([restored_param], lr=0.01)
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["adam_eps"] == 1e-6
    assert restored.param_groups[0]["hyperball_eps"] == 1e-9
    assert restored.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert restored.state[restored_param]["step"] == optimizer.state[param]["step"]
    for key in ("exp_avg", "exp_avg_sq", "radius"):
        value = restored.state[restored_param][key]
        assert value.dtype == torch.float32
        assert value.device == restored_param.device
        assert torch.equal(value, optimizer.state[param][key])

    param.grad = torch.randn_like(param)
    restored_param.grad = param.grad.clone()
    optimizer.step()
    restored.step()
    assert torch.equal(param, restored_param)


def test_adamhoptimizer_add_param_group():
    initial = torch.ones(2, 2)
    original = torch.nn.Parameter(initial.clone())
    added = torch.nn.Parameter(initial.clone())
    lm_head = torch.nn.Parameter(initial.clone())
    lr, weight_decay, added_decay = 0.1, 0.4, 0.2
    optimizer = AdamHOptimizer(
        [("original.weight", original)], lr=lr, weight_decay=weight_decay
    )
    optimizer.add_param_group(
        {
            "params": [("added.weight", added), ("lm_head.weight", lm_head)],
            "weight_decay": added_decay,
        }
    )

    assert optimizer.defaults["weight_decay"] == weight_decay
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert optimizer.param_groups[1]["weight_decay"] == added_decay
    for param in (original, added, lm_head):
        param.grad = torch.zeros_like(param)
    optimizer.step()
    for param in (original, added, lm_head):
        assert torch.equal(param, initial)
        assert "radius" in optimizer.state[param]


@pytest.mark.parametrize("matrix_cls", MUON_MATRIX_CLASSES)
@pytest.mark.parametrize("fallback_cls", ["adamw", "lion"])
@pytest.mark.parametrize("qk_per_head", [False, True])
@pytest.mark.parametrize("v_per_head", [False, True])
def test_compositeoptimizer_state_dict(
    matrix_cls, fallback_cls, qk_per_head, v_per_head
):
    cfg = _make_cfg(tie=False)
    fallback_kwargs = {} if fallback_cls == "lion" else {"fused": False}
    cfg.optimizer = OptimizerConfig(
        "composite",
        lr=cfg.optimizer.lr,
        optimizer_kwargs={
            "matrix": {
                "optimizer_cls": matrix_cls,
                "optimizer_kwargs": {
                    "qk_per_head": qk_per_head,
                    "v_per_head": v_per_head,
                },
            },
            "fallback": {
                "optimizer_cls": fallback_cls,
                "optimizer_kwargs": fallback_kwargs,
            },
        },
    )
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)
    scheduler = build_scheduler(opt, cfg)
    scheduler.step()
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    opt.step()
    for name, p in model.named_parameters():
        assert not torch.equal(p, before[name]), f"{name} did not update"

    state = copy.deepcopy(opt.state_dict())
    assert set(state) == {"matrix", "matrix_cls", "fallback", "fallback_cls"}
    assert state["matrix_cls"] == matrix_cls
    assert state["fallback_cls"] == fallback_cls

    restored_model = build_model(cfg)
    restored_model.load_state_dict(model.state_dict())
    restored = build_optimizer(restored_model, cfg)
    restored.load_state_dict(state)
    restored_scheduler = build_scheduler(restored, cfg)
    restored_scheduler.load_state_dict(scheduler.state_dict())

    scheduler.step()
    restored_scheduler.step()
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        gradient = torch.randn_like(param)
        param.grad = gradient.clone()
        restored_param.grad = gradient.clone()
    opt.step()
    restored.step()
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(param, restored_param)
        for key, value in opt.state[param].items():
            torch.testing.assert_close(
                value, restored.state[restored_param][key], atol=0, rtol=0
            )
    for group, restored_group in zip(opt.param_groups, restored.param_groups):
        assert group["weight_decay"] == restored_group["weight_decay"]
        assert group.get("max_lr") == restored_group.get("max_lr")


@pytest.mark.parametrize("empty_partition", ["matrix", "fallback"])
def test_build_optimizer_empty_partition(empty_partition):
    model = torch.nn.Module()
    model.proj = torch.nn.Parameter(
        torch.arange(1.0, 7.0).reshape(2, 3),
        requires_grad=empty_partition == "fallback",
    )
    model.lm_head = torch.nn.Parameter(
        torch.ones(2, 3), requires_grad=empty_partition == "matrix"
    )
    model.matrix_bias = torch.nn.Parameter(
        torch.ones(2, 3), requires_grad=empty_partition == "matrix"
    )
    cfg = TrainConfig(
        optimizer=OptimizerConfig(
            "composite",
            lr=0.1,
            optimizer_kwargs={
                "matrix": {"optimizer_cls": "muonh"},
                "fallback": {"optimizer_kwargs": {"fused": False}},
            },
        )
    )
    optimizer = build_optimizer(model, cfg)
    assert all(group["max_lr"] == cfg.optimizer.lr for group in optimizer.param_groups)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    optimizer.step()
    for name, param in model.named_parameters():
        assert torch.equal(param, before[name]) == (not param.requires_grad)
        assert (param in optimizer.state) == param.requires_grad
        if param.requires_grad:
            assert ("radius" in optimizer.state[param]) == (param is model.proj)

    restored_model = copy.deepcopy(model)
    restored = build_optimizer(restored_model, cfg)
    restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        if param.requires_grad:
            restored_param.grad = param.grad.clone()
    optimizer.step()
    restored.step()
    for param, restored_param in zip(model.parameters(), restored_model.parameters()):
        assert torch.equal(param, restored_param)


# --------------------------------------------------------------------------- #
# 3. Scheduler classes                                                        #
# --------------------------------------------------------------------------- #


def test_constant_scheduler_warmup_ramps_linearly():
    opt = _dummy_optimizer(1e-3)
    sched = ConstantLRScheduler(opt, warmup_steps=10, max_lr=1e-3)
    # Step 1..10: linear ramp from 0 to max_lr
    sched.step()  # step 1
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3 * 1 / 10)
    for _ in range(9):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_constant_scheduler_plateau_stays_at_max_lr():
    opt = _dummy_optimizer(2e-3)
    sched = ConstantLRScheduler(opt, warmup_steps=5, max_lr=2e-3)
    for _ in range(100):
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-3)


def test_constant_scheduler_state_dict_roundtrip():
    opt = _dummy_optimizer(1e-3)
    sched = ConstantLRScheduler(opt, warmup_steps=5, max_lr=1e-3)
    for _ in range(7):
        sched.step()
    state = sched.state_dict()

    opt2 = _dummy_optimizer(1e-3)
    sched2 = ConstantLRScheduler(opt2, warmup_steps=5, max_lr=1e-3)
    sched2.load_state_dict(state)
    assert sched2.current_step == 7
    # Verify the resumed scheduler produces the same LR as the original at the next step.
    sched.step()
    sched2.step()
    assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])


def test_constant_scheduler_zero_warmup_immediately_at_max_lr():
    opt = _dummy_optimizer(5e-4)
    sched = ConstantLRScheduler(opt, warmup_steps=0, max_lr=5e-4)
    sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-4)


@pytest.mark.parametrize(
    ("warmup_steps", "expected_lrs"),
    [
        (2, [0.5, 1.0, 0.8125, 0.625, 0.4375, 0.25, 0.25]),
        (0, [0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.25]),
    ],
)
def test_constant_decay_scheduler_trajectory_and_floor(warmup_steps, expected_lrs):
    opt = _dummy_optimizer(1.0)
    sched = ConstantDecayScheduler(
        opt, warmup_steps=warmup_steps, max_steps=6, min_lr=0.25, max_lr=1.0
    )
    for expected_lr in expected_lrs:
        sched.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(expected_lr)


def test_constant_decay_scheduler_state_dict_roundtrip():
    opt = _dummy_optimizer(1.0)
    sched = ConstantDecayScheduler(
        opt, warmup_steps=2, max_steps=6, min_lr=0.2, max_lr=1.0
    )
    for _ in range(4):
        sched.step()

    opt2 = _dummy_optimizer(1.0)
    restored = ConstantDecayScheduler(
        opt2, warmup_steps=2, max_steps=6, min_lr=0.2, max_lr=1.0
    )
    restored.load_state_dict(sched.state_dict())

    sched.step()
    restored.step()
    assert opt2.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])


@pytest.mark.parametrize(
    "scheduler_name", ["cosine_decay", "constant", "constant_decay"]
)
def test_scheduler_scales_resolved_group_rates(scheduler_name):
    cfg = _make_cfg(tie=False, lr_mult={"lm_head": 0.2})
    cfg.optimizer.lr_scheduler_cls = scheduler_name
    cfg.optimizer.lr_scheduler_kwargs = {"warmup_steps": 10}
    if scheduler_name != "constant":
        cfg.optimizer.lr_scheduler_kwargs["min_lr"] = 1e-4
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    groups_by_param = {
        id(param): group for group in opt.param_groups for param in group["params"]
    }
    lm_head_group = groups_by_param[id(model.lm_head.weight)]
    token_emb_group = groups_by_param[id(model.token_emb.weight)]

    assert lm_head_group["max_lr"] == pytest.approx(0.2 * cfg.optimizer.lr)
    assert token_emb_group["max_lr"] == cfg.optimizer.lr

    sched.step()
    warmup_lr = cfg.optimizer.lr / cfg.optimizer.lr_scheduler_kwargs["warmup_steps"]
    assert lm_head_group["lr"] == pytest.approx(0.2 * warmup_lr)
    assert token_emb_group["lr"] == pytest.approx(warmup_lr)

    for _ in range(cfg.optimizer.lr_scheduler_kwargs["warmup_steps"] - 1):
        sched.step()
    assert lm_head_group["lr"] == pytest.approx(0.2 * cfg.optimizer.lr)
    assert token_emb_group["lr"] == pytest.approx(cfg.optimizer.lr)

    for _ in range(
        cfg.training.max_steps - cfg.optimizer.lr_scheduler_kwargs["warmup_steps"]
    ):
        sched.step()
    final_lr = cfg.optimizer.lr_scheduler_kwargs.get("min_lr", cfg.optimizer.lr)
    assert token_emb_group["lr"] == pytest.approx(final_lr)
    assert lm_head_group["lr"] == pytest.approx(0.2 * final_lr)


# --------------------------------------------------------------------------- #
# 4. build_scheduler function                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "expected_class"),
    [
        ("cosine_decay", CosineDecayScheduler),
        ("constant", ConstantLRScheduler),
        ("constant_decay", ConstantDecayScheduler),
    ],
)
def test_build_scheduler(name, expected_class):
    cfg = _make_cfg()
    cfg.optimizer = OptimizerConfig(lr_scheduler_cls=name)
    opt = _dummy_optimizer(cfg.optimizer.lr)
    assert isinstance(build_scheduler(opt, cfg), expected_class)


def test_build_scheduler_unknown_name_raises():
    cfg = _make_cfg()
    cfg.optimizer.lr_scheduler_cls = "linear"
    opt = _dummy_optimizer(cfg.optimizer.lr)
    with pytest.raises(ValueError, match="unknown scheduler"):
        build_scheduler(opt, cfg)
