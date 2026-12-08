"""Tests for src/training/optimizer.py.

Organized in source-file order:
  1. LionOptimizer class
  2. build_optimizer function
  3. Scheduler classes (Constant / Cosine)
  4. build_scheduler function
"""

import copy

import pytest
import torch

from src.utils.config import TrainConfig, ModelConfig, OptimizerConfig
from src.model import build_model
from src.training.optimizer import (
    AdamCOptimizer,
    AdamHOptimizer,
    AdamWOptimizer,
    LionOptimizer,
    MuonOptimizer,
    MuonCOptimizer,
    MuonHOptimizer,
    MuonAdamOptimizer,
    build_optimizer,
    build_scheduler,
    ConstantDecayScheduler,
    ConstantLRScheduler,
    CosineDecayScheduler,
)

MUON_CLASSES = ["muon", "muonc", "muons", "muonh"]
ADAM_CLASSES = ["adamw", "adamc", "adamh"]
HYPERBALL_NOOP_CASES = ["zero_lr", "missing_gradient"]


# --------------------------------------------------------------------------- #
# Shared helpers                                                              #
# --------------------------------------------------------------------------- #


def _make_cfg(
    tie: bool = False,
    lr_mult: dict | None = None,
    optimizer_cls: str = "adamw",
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
        optimizer_cls,
        lr=1e-3,
        lr_mult=lr_mult if lr_mult is not None else {"lm_head": 1.0},
        lr_scheduler_cls="cosine_decay",
        lr_scheduler_kwargs={"warmup_steps": 10, "min_lr": 1e-4},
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


def test_adamc_step_matches_adamw_at_peak_lr():
    param_adamc = torch.nn.Parameter(torch.tensor([2.0, -3.0]))
    param_adamw = torch.nn.Parameter(param_adamc.detach().clone())
    lr, weight_decay = 1e-3, 0.5
    optimizer_adamc = AdamCOptimizer(
        [
            {
                "params": [param_adamc],
                "use_corrected_weight_decay": True,
                "max_lr": lr,
            }
        ],
        lr=lr,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    optimizer_adamw = torch.optim.AdamW(
        [param_adamw],
        lr=lr,
        weight_decay=weight_decay,
        foreach=False,
        fused=False,
    )
    gradient = torch.tensor([0.25, -0.5])
    param_adamc.grad = gradient.clone()
    param_adamw.grad = gradient.clone()

    optimizer_adamc.step()
    optimizer_adamw.step()

    assert torch.equal(param_adamc.detach(), param_adamw.detach())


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


def test_build_optimizer_dispatches_to_adamc():
    cfg = _make_cfg(tie=False, optimizer_cls="adamc")
    cfg.optimizer.lr = 2e-3
    cfg.optimizer.lr_mult = {"q_proj": 0.5, "lm_head": 1.0}
    cfg.model.residual_cls = "attn_res"
    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)

    assert isinstance(optimizer, AdamCOptimizer)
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
    cfg = _make_cfg(optimizer_cls="adamc")
    optimizer = build_optimizer(model, cfg)

    assert optimizer.param_groups[0]["use_corrected_weight_decay"]


def test_build_optimizer_adamc_raise_error():
    cfg = _make_cfg(tie=False, optimizer_cls="adamc")
    cfg.optimizer.optimizer_kwargs["max_lr"] = cfg.optimizer.lr * 2

    with pytest.raises(TypeError):
        build_optimizer(build_model(cfg), cfg)


def test_build_optimizer_adamc_corrects_moe_weights():
    cfg = _make_moe_cfg(False)
    cfg.optimizer = OptimizerConfig("adamc", lr=1e-3)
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
    cfg = _make_cfg(optimizer_cls="lion")
    cfg.optimizer.optimizer_kwargs["weight_decay"] = 0.3
    model = build_model(cfg)
    optimizer = build_optimizer(model, cfg)
    assert isinstance(optimizer, LionOptimizer)
    for group in optimizer.param_groups:
        for name, param in zip(group["param_names"], group["params"], strict=True):
            assert model.get_parameter(name) is param
    groups_by_param = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    assert groups_by_param[id(model.lm_head.weight)]["weight_decay"] == 0.3
    assert groups_by_param[id(model.blocks[0].norm1.weight)]["weight_decay"] == 0.0


@pytest.mark.parametrize("muon_cls", MUON_CLASSES)
def test_build_optimizer_muon_nested_kwargs(muon_cls):
    cfg = _make_cfg(tie=False, optimizer_cls="muonadam")
    cfg.optimizer.optimizer_kwargs["muon_cls"] = muon_cls
    cfg.optimizer.optimizer_kwargs["muon_kwargs"] = {
        "momentum": 0.8,
        "nesterov": False,
        "ns_steps": 3,
        "adjust_lr_fn": "original",
        "eps": 1e-7,
    }
    cfg.optimizer.optimizer_kwargs["adam_kwargs"] = {
        "betas": (0.8, 0.9),
        "eps": 1e-7,
        "fused": False,
    }
    opt = build_optimizer(build_model(cfg), cfg)

    assert opt.muon.param_groups[0]["momentum"] == 0.8
    assert not opt.muon.param_groups[0]["nesterov"]
    assert opt.muon.param_groups[0]["ns_steps"] == 3
    assert opt.muon.param_groups[0]["adjust_lr_fn"] == (
        None if muon_cls == "muonh" else "original"
    )
    assert opt.muon.param_groups[0]["eps"] == 1e-7
    assert opt.adam.defaults["betas"] == (0.8, 0.9)
    assert opt.adam.defaults["eps"] == 1e-7
    assert opt.adam.defaults["fused"] is False


def test_build_optimizer_muon_ignores_unknown_kwargs():
    cfg = _make_cfg(tie=False, optimizer_cls="muonadam")
    cfg.optimizer = OptimizerConfig(
        "muonadam", lr=1e-3, optimizer_kwargs={"betas": (0.9, 0.95)}
    )
    opt = build_optimizer(build_model(cfg), cfg)

    assert isinstance(opt, MuonAdamOptimizer)


def _make_moe_cfg(tie: bool) -> TrainConfig:
    cfg = _make_cfg(tie=tie, optimizer_cls="muonadam")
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
                },
            }
        ],
    )
    return cfg


@pytest.mark.parametrize("muon_cls", MUON_CLASSES)
@pytest.mark.parametrize("adam_cls", ADAM_CLASSES)
@pytest.mark.parametrize("lr_mult", [0.0, 0.5])
@pytest.mark.parametrize("tie", [False, True])
def test_build_optimizer_muonadam_groups(muon_cls, adam_cls, lr_mult, tie):
    cfg = _make_moe_cfg(tie)
    cfg.optimizer = OptimizerConfig(
        "muonadam",
        lr=cfg.optimizer.lr,
        lr_mult={"router": lr_mult, "q_proj": lr_mult, "expert_": lr_mult},
        optimizer_kwargs={
            "muon_cls": muon_cls,
            "muon_kwargs": {"weight_decay": 0.4},
            "adam_cls": adam_cls,
            "adam_kwargs": {"weight_decay": 0.3, "fused": False},
        },
    )
    model = build_model(cfg)
    model.matrix_bias = torch.nn.Parameter(torch.ones(2, 3))
    model.matrix_ln = torch.nn.Parameter(torch.ones(2, 3))
    opt = build_optimizer(model, cfg)

    assert isinstance(opt, MuonAdamOptimizer)
    assert (
        type(opt.muon)
        is {
            "muon": MuonOptimizer,
            "muonc": MuonCOptimizer,
            "muons": MuonOptimizer,
            "muonh": MuonHOptimizer,
        }[muon_cls]
    )
    if adam_cls == "adamh":
        assert type(opt.adam) is AdamHOptimizer
    else:
        assert type(opt.adam) is (
            AdamWOptimizer if adam_cls == "adamw" else AdamCOptimizer
        )
    assert opt.muon.param_groups[0]["ns_steps"] == 5
    assert opt.muon.param_groups[0]["ns_coefficients"] == (3.4445, -4.7750, 2.0315)

    groups_by_param = {
        id(param): group for group in opt.param_groups for param in group["params"]
    }
    params = dict(model.named_parameters())
    muon_ids = {
        id(param) for group in opt.muon.param_groups for param in group["params"]
    }
    adam_ids = {
        id(param) for group in opt.adam.param_groups for param in group["params"]
    }
    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    assert set(groups_by_param) == trainable_ids
    assert sum(len(group["params"]) for group in opt.param_groups) == len(trainable_ids)

    q_proj = params["blocks.0.attn.q_proj.weight"]
    router = params["blocks.0.mlp.router.gate.weight"]
    assert id(q_proj) in muon_ids
    assert groups_by_param[id(q_proj)]["lr"] == cfg.optimizer.lr * lr_mult
    assert groups_by_param[id(q_proj)]["max_lr"] == cfg.optimizer.lr * lr_mult
    for projection in ("gate_proj", "up_proj"):
        shared = params[f"blocks.0.mlp.shared_expert.{projection}.weight"]
        assert id(shared) in muon_ids
    expected_matrix_ids = {
        id(param)
        for param in model.parameters()
        if param.requires_grad and param.ndim >= 2
    }
    selected_ids = muon_ids if muon_cls == "muons" else adam_ids
    muon_decay = 0.0 if muon_cls == "muonh" else 0.4
    assert id(router) in selected_ids
    assert id(model.token_emb.weight) in selected_ids
    assert id(model.lm_head.weight) in selected_ids
    assert id(model.pos_emb.embedding.weight) in selected_ids
    assert groups_by_param[id(q_proj)]["weight_decay"] == muon_decay
    for param in (
        router,
        model.token_emb.weight,
        model.lm_head.weight,
        model.pos_emb.embedding.weight,
    ):
        assert groups_by_param[id(param)]["weight_decay"] == (
            muon_decay if muon_cls == "muons" else 0.3
        )
    for param in (model.matrix_bias, model.matrix_ln):
        assert id(param) in (adam_ids if muon_cls == "muonh" else muon_ids)
        assert groups_by_param[id(param)]["weight_decay"] == 0.0
    if muon_cls == "muons":
        assert muon_ids == expected_matrix_ids
    assert groups_by_param[id(q_proj)]["use_corrected_weight_decay"] == (
        muon_cls == "muonc"
    )
    assert groups_by_param[id(router)]["use_corrected_weight_decay"] == (
        muon_cls != "muons" and adam_cls == "adamc"
    )
    assert not groups_by_param[id(model.token_emb.weight)]["use_corrected_weight_decay"]
    assert not groups_by_param[id(model.lm_head.weight)]["use_corrected_weight_decay"]
    assert not groups_by_param[id(params["blocks.0.norm1.weight"])][
        "use_corrected_weight_decay"
    ]

    expert_params = [
        param for name, param in params.items() if "expert_" in name and param.ndim == 3
    ]
    assert expert_params
    for param in expert_params:
        assert id(param) in muon_ids
        assert groups_by_param[id(param)]["use_corrected_weight_decay"] == (
            muon_cls == "muonc"
        )
    for name, param in params.items():
        if id(param) in muon_ids:
            assert param.ndim >= 2
            if muon_cls != "muons":
                assert (
                    "router" not in name and "emb" not in name and "lm_head" not in name
                )

    if muon_cls == "muonh":
        for group in opt.muon.param_groups:
            assert group["weight_decay"] == 0.0
            assert group["adjust_lr_fn"] is None
        if lr_mult == 0.0:
            before = q_proj.detach().clone()
            q_proj.grad = torch.ones_like(q_proj)
            opt.step()
            assert torch.equal(q_proj, before)

    for group in opt.param_groups:
        assert "use_muon" not in group
        assert group["lr"] == group["max_lr"]

    build_scheduler(opt, cfg).step()
    assert groups_by_param[id(q_proj)]["lr"] == pytest.approx(
        cfg.optimizer.lr * lr_mult / cfg.optimizer.lr_scheduler_kwargs["warmup_steps"]
    )
    assert groups_by_param[id(model.lm_head.weight)]["lr"] == pytest.approx(
        cfg.optimizer.lr / cfg.optimizer.lr_scheduler_kwargs["warmup_steps"]
    )
    expected = {}
    for group in opt.param_groups:
        lr = group["lr"]
        decay = group["weight_decay"]
        if group["use_corrected_weight_decay"] and lr != 0.0:
            decay *= lr / group["max_lr"]
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
            expected[id(param)] = param.detach() * (1 - lr * decay)
    opt.step()
    for param in model.parameters():
        assert torch.equal(param, expected[id(param)])
        if adam_cls == "adamh" and id(param) in adam_ids:
            assert "radius" not in opt.adam.state[param]
        if muon_cls == "muonh":
            assert ("radius" in opt.state[param]) == (id(param) in muon_ids)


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
        eps=1e-7,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    p_ref = torch.nn.Parameter(init.clone())
    p_mine = torch.nn.Parameter(init.clone())
    ref = torch.optim.Muon([p_ref], **hp)
    mine = MuonOptimizer([p_mine], **hp)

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
        eps=1e-7,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )
    stacked = torch.nn.Parameter(stack_init.clone())
    slices = [torch.nn.Parameter(stack_init[e].clone()) for e in range(E)]
    opt_stacked = MuonOptimizer([stacked], **hp)
    opt_slices = torch.optim.Muon(slices, **hp)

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
        eps=1e-7,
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


def test_muonhoptimizer_step():
    initial = torch.arange(1.0, 13.0).reshape(2, 2, 3) / 8
    param = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer([param], lr=0.1)
    param.grad = torch.ones_like(param)

    optimizer.step()

    radius = initial.norm(dim=(-2, -1), keepdim=True)
    assert not torch.equal(param, initial)
    assert torch.equal(optimizer.state[param]["radius"], radius)
    torch.testing.assert_close(
        param.norm(dim=(-2, -1), keepdim=True), radius, atol=5.8e-6, rtol=0
    )


@pytest.mark.parametrize("case", HYPERBALL_NOOP_CASES)
def test_muonhoptimizer_step_noop(case):
    initial = torch.ones(2, 3)
    param = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer(
        [param], lr=0.0 if case == "zero_lr" else 0.1, momentum=0.0
    )
    if case == "zero_lr":
        param.grad = torch.ones_like(param)
    optimizer.step()

    assert torch.equal(param, initial)
    if case == "zero_lr":
        assert torch.equal(optimizer.state[param]["momentum_buffer"], param.grad)
        assert "radius" in optimizer.state[param]
    else:
        assert param not in optimizer.state


def test_muonhoptimizer_state_dict_roundtrip():
    torch.manual_seed(10)
    param = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.bfloat16))
    optimizer = MuonHOptimizer([param], lr=0.07)
    param.grad = torch.randn_like(param)
    optimizer.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    for state in checkpoint["state"].values():
        state["radius"] = state["radius"].cpu()

    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = MuonHOptimizer([restored_param], lr=0.07)
    restored.load_state_dict(checkpoint)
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
    router = torch.nn.Parameter(initial.clone())
    optimizer = MuonHOptimizer(
        [("proj.weight", projection)], lr=0.1, weight_decay=0.7, adjust_lr_fn="original"
    )
    optimizer.add_param_group(
        {
            "params": [("added.weight", added), ("router.weight", router)],
            "weight_decay": 0.2,
            "adjust_lr_fn": "match_rms_adamw",
        }
    )

    assert optimizer.defaults["weight_decay"] == 0.7
    assert optimizer.defaults["adjust_lr_fn"] == "original"
    original_group, added_group = optimizer.param_groups
    assert original_group["weight_decay"] == 0.0
    assert original_group["adjust_lr_fn"] is None
    assert added_group["weight_decay"] == 0.2
    assert added_group["adjust_lr_fn"] == "match_rms_adamw"

    for param in (projection, added, router):
        param.grad = torch.ones_like(param)
    optimizer.step()
    assert not torch.equal(projection, initial)
    assert torch.equal(added, projection)
    assert torch.equal(router, projection)
    radius = initial.norm(dim=(-2, -1), keepdim=True)
    for param in (projection, added, router):
        assert torch.equal(optimizer.state[param]["radius"], radius)


def test_adamhoptimizer_step():
    initial = torch.tensor([[1.0, 2.0], [-2.0, 1.0]])
    projection = torch.nn.Parameter(initial.clone())
    reference_projection = torch.nn.Parameter(initial.clone())
    router = torch.nn.Parameter(torch.ones(2, 2))
    lr, weight_decay, group_decay = 0.1, 0.5, 0.2
    optimizer = AdamHOptimizer(
        [
            {
                "params": [("proj.weight", projection), ("router.weight", router)],
                "weight_decay": group_decay,
            }
        ],
        lr=lr,
        weight_decay=weight_decay,
    )
    reference = AdamHOptimizer([reference_projection], lr=lr)
    projection.grad = torch.ones_like(projection)
    reference_projection.grad = projection.grad.clone()
    router.grad = torch.zeros_like(router)

    optimizer.step()
    reference.step()

    radius = initial.norm(dim=(-2, -1), keepdim=True)
    assert not torch.equal(projection, initial)
    assert torch.equal(projection, reference_projection)
    assert torch.equal(optimizer.state[projection]["radius"], radius)
    torch.testing.assert_close(
        projection.norm(dim=(-2, -1), keepdim=True), radius, atol=5.8e-6, rtol=0
    )
    assert optimizer.defaults["weight_decay"] == weight_decay
    assert optimizer.param_groups[0]["weight_decay"] == group_decay
    assert torch.equal(router, torch.full_like(router, 1 - lr * group_decay))
    assert "radius" not in optimizer.state[router]


@pytest.mark.parametrize("case", HYPERBALL_NOOP_CASES)
def test_adamhoptimizer_step_noop(case):
    initial = torch.ones(2, 3)
    param = torch.nn.Parameter(initial.clone())
    optimizer = AdamHOptimizer(
        [param], lr=0.0 if case == "zero_lr" else 0.1, betas=(0.0, 0.0)
    )
    if case == "zero_lr":
        param.grad = torch.ones_like(param)
    optimizer.step()

    assert torch.equal(param, initial)
    if case == "zero_lr":
        assert optimizer.state[param]["step"] == 1
        assert torch.equal(optimizer.state[param]["exp_avg"], param.grad)
        assert "radius" in optimizer.state[param]
    else:
        assert param not in optimizer.state


def test_adamhoptimizer_state_dict_roundtrip():
    torch.manual_seed(73)
    param = torch.nn.Parameter(torch.randn(2, 3, dtype=torch.bfloat16))
    optimizer = AdamHOptimizer([param], lr=0.09)
    param.grad = torch.randn_like(param)
    optimizer.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    for state in checkpoint["state"].values():
        for key in ("exp_avg", "exp_avg_sq", "radius"):
            state[key] = state[key].cpu()

    restored_param = torch.nn.Parameter(param.detach().clone())
    restored = AdamHOptimizer([restored_param], lr=0.01)
    restored.load_state_dict(checkpoint)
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


def test_adamhoptimizer_add_param_group_weight_decay():
    initial = torch.ones(2, 2)
    original = torch.nn.Parameter(initial.clone())
    added = torch.nn.Parameter(initial.clone())
    router = torch.nn.Parameter(initial.clone())
    reference_router = torch.nn.Parameter(initial.clone())
    lr, weight_decay, added_decay = 0.1, 0.4, 0.2
    optimizer = AdamHOptimizer(
        [("original.weight", original)], lr=lr, weight_decay=weight_decay
    )
    optimizer.add_param_group(
        {
            "params": [("added.weight", added), ("router.weight", router)],
            "weight_decay": added_decay,
        }
    )
    reference = AdamHOptimizer(
        [("router.weight", reference_router)], lr=lr, weight_decay=added_decay
    )

    assert optimizer.defaults["weight_decay"] == weight_decay
    assert optimizer.param_groups[0]["weight_decay"] == 0.0
    assert optimizer.param_groups[1]["weight_decay"] == added_decay
    for param in (original, added, router):
        param.grad = torch.zeros_like(param)
    optimizer.step()
    for param in (original, added):
        assert torch.equal(param, initial)
        assert "radius" in optimizer.state[param]
    decay_factor = 1 - lr * added_decay
    after_decay = initial * decay_factor
    assert torch.equal(router, after_decay)
    assert "radius" not in optimizer.state[router]
    reference_router.grad = router.grad.clone()
    reference.step()
    router.grad = torch.ones_like(router)
    reference_router.grad = router.grad.clone()
    optimizer.step()
    reference.step()
    assert not torch.equal(router, after_decay * decay_factor)
    assert torch.equal(router, reference_router)


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("weight_decay", [0.0, 0.3])
def test_build_optimizer_adamh_groups(tie, weight_decay):
    cfg = _make_moe_cfg(tie)
    cfg.optimizer = OptimizerConfig(
        "adamh",
        lr=0.01,
        optimizer_kwargs={"weight_decay": weight_decay},
        lr_mult={"q_proj": 0, "router": 0.2},
    )
    model = build_model(cfg)
    model.matrix_bias = torch.nn.Parameter(torch.ones(2, 3))
    model.matrix_ln = torch.nn.Parameter(torch.ones(2, 3))
    optimizer = build_optimizer(model, cfg)
    assert type(optimizer) is AdamHOptimizer
    scheduler = build_scheduler(optimizer, cfg)
    groups = {
        id(param): group
        for group in optimizer.param_groups
        for param in group["params"]
    }
    params = dict(model.named_parameters())
    constrained = (
        params["blocks.0.attn.q_proj.weight"],
        params["blocks.0.mlp.shared_expert.gate_proj.weight"],
    )
    fallback = (
        model.token_emb.weight,
        model.pos_emb.embedding.weight,
        model.lm_head.weight,
        params["blocks.0.mlp.router.gate.weight"],
    )
    no_decay = (model.matrix_bias, model.matrix_ln, params["blocks.0.norm1.weight"])
    for param in (constrained[0], *no_decay):
        assert groups[id(param)]["weight_decay"] == 0.0
    for param in fallback:
        assert groups[id(param)]["weight_decay"] == weight_decay
    assert groups[id(constrained[1])] is groups[id(model.token_emb.weight)]
    for group in optimizer.param_groups:
        assert "use_muon" not in group
        assert group["lr"] == group["max_lr"]

    before = {
        param: param.detach().clone() for param in (*constrained, *fallback, *no_decay)
    }
    for param in before:
        param.grad = torch.zeros_like(param)
    optimizer.step()
    for param in (*constrained, *no_decay):
        assert torch.equal(param, before[param])
    for param in fallback:
        lr = groups[id(param)]["lr"]
        assert torch.equal(param, before[param] * (1 - lr * weight_decay))

    for param in params.values():
        param.grad = torch.randn_like(param)
    optimizer.step()
    assert torch.equal(constrained[0], before[constrained[0]])
    for param in constrained:
        assert "radius" in optimizer.state[param]
    for param in (*fallback, *no_decay):
        assert "radius" not in optimizer.state[param]
    scheduler.step()
    assert groups[id(constrained[0])]["lr"] == 0.0
    assert groups[id(params["blocks.0.mlp.router.gate.weight"])]["lr"] == pytest.approx(
        0.2 * scheduler.get_lr()
    )

    checkpoint = copy.deepcopy(optimizer.state_dict())
    for group in checkpoint["param_groups"]:
        del group["param_names"]
    restored_model = copy.deepcopy(model)
    restored = build_optimizer(restored_model, cfg)
    restored.load_state_dict(checkpoint)
    for param, restored_param in zip(params.values(), restored_model.parameters()):
        param.grad = torch.randn_like(param)
        restored_param.grad = param.grad.clone()
    optimizer.step()
    restored.step()
    for param, restored_param in zip(params.values(), restored_model.parameters()):
        assert torch.equal(param, restored_param)


@pytest.mark.parametrize("muon_cls", MUON_CLASSES)
@pytest.mark.parametrize("adam_cls", ADAM_CLASSES)
def test_muonadamoptimizer_state_dict(muon_cls, adam_cls, device):
    cfg = _make_cfg(tie=False, optimizer_cls="muonadam")
    cfg.optimizer = OptimizerConfig(
        "muonadam",
        lr=cfg.optimizer.lr,
        optimizer_kwargs={
            "muon_cls": muon_cls,
            "adam_cls": adam_cls,
            "adam_kwargs": {} if adam_cls == "adamh" else {"fused": device == "cuda"},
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
    assert set(state) == {"muon", "muon_cls", "adam", "adam_cls"}
    assert state["muon_cls"] == muon_cls
    assert state["adam_cls"] == adam_cls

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


@pytest.mark.parametrize("empty_partition", ["muon", "adam"])
def test_build_optimizer_muonadam_empty_partition(empty_partition):
    model = torch.nn.Module()
    model.proj = torch.nn.Parameter(
        torch.arange(1.0, 7.0).reshape(2, 3), requires_grad=empty_partition == "adam"
    )
    model.lm_head = torch.nn.Parameter(
        torch.ones(2, 3), requires_grad=empty_partition == "muon"
    )
    model.matrix_bias = torch.nn.Parameter(
        torch.ones(2, 3), requires_grad=empty_partition == "muon"
    )
    cfg = TrainConfig(
        optimizer=OptimizerConfig(
            "muonadam",
            lr=0.1,
            optimizer_kwargs={"muon_cls": "muonh", "adam_kwargs": {"fused": False}},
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


CHECKPOINT_MISMATCH_CASES = [
    ("muon_cls", "muon", "muons"),
    ("muon_cls", "muon", "muonc"),
    ("muon_cls", "muons", "muon"),
    ("adam_cls", "adamw", "adamc"),
    ("adam_cls", "adamh", "adamw"),
]


@pytest.mark.parametrize("case", CHECKPOINT_MISMATCH_CASES)
def test_muonadamoptimizer_load_state_dict_raise_error(case):
    selector, saved_value, configured_value = case
    base_cfg = _make_cfg(tie=False, optimizer_cls="muonadam")
    base_cfg.optimizer = OptimizerConfig(
        "muonadam", lr=base_cfg.optimizer.lr, optimizer_kwargs={selector: saved_value}
    )
    state = build_optimizer(build_model(base_cfg), base_cfg).state_dict()
    mismatched_cfg = _make_cfg(tie=False, optimizer_cls="muonadam")
    mismatched_cfg.optimizer = OptimizerConfig(
        "muonadam",
        lr=mismatched_cfg.optimizer.lr,
        optimizer_kwargs={selector: configured_value},
    )

    with pytest.raises(ValueError):
        build_optimizer(build_model(mismatched_cfg), mismatched_cfg).load_state_dict(
            state
        )


@pytest.mark.parametrize("selector", ["muon_cls", "adam_cls"])
def test_muonadamoptimizer_raise_error(selector):
    with pytest.raises(ValueError):
        MuonAdamOptimizer(
            [torch.nn.Parameter(torch.ones(2, 3))],
            [torch.nn.Parameter(torch.ones(3))],
            lr=1e-3,
            **{selector: "invalid"},
        )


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
