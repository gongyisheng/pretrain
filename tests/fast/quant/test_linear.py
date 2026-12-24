# todo: test refactory
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.metrics.convert import apply_quantization_monitoring
from src.metrics.quant import QuantizationStats, set_quantization_monitoring_status
from src.model import build_model
from src.quant.convert import apply_quantization, enable_quantization
from src.quant.linear import QuantizedLinear, quantized_mm
from src.quant.rotation import apply_rotation_on_axes, build_rotation
from src.quant.utils import is_fp4, is_quantized, resolve_scale
from src.utils.config import (
    ModelConfig,
    QuantizationConfig,
    TrainConfig,
    TrainingConfig,
)
from tests.fast.helper import cuda_capability_at_least, cuda_sm89_or_newer
from tests.fast.quant.helper import (
    ALL_FORMATS,
    FORWARD_DTYPES,
    BACKWARD_DTYPES,
    INT4_W8A16_DTYPES,
    FP8_E4M3_W8A8_E5M2_G8_DTYPES,
    SCALE_PAIRS,
    SCALE_TRIPLES,
    TENSORWISE,
    ROWWISE,
    BLOCKWISE1D_128,
    BLOCKWISE2D_128,
    mm_ref,
    operand_fmt,
    rel,
    roundtrip,
    rule,
    skip_unsupported_dtype_scale,
    skip_unsupported_fmt_scale,
    scale_combinations,
    uses_fp4_gemm,
)


PASSTHROUGH_DTYPES = [
    ("fp32", torch.float32),
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
]
OUT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
INT4_W8A16_DGRAD_W8_DTYPES = {
    "weight": {"fwd": "int4", "dgrad": "int8"},
    "act": "bf16",
    "grad_out": "bf16",
}
INT4_W8A8G8_DTYPES = {
    "weight": "int4",
    "act": "int8",
    "grad_out": "int8",
}
LINEAR_FORWARD_DTYPES = FORWARD_DTYPES + [INT4_W8A8G8_DTYPES]
LINEAR_BACKWARD_DTYPES = BACKWARD_DTYPES + [
    INT4_W8A16_DGRAD_W8_DTYPES,
    INT4_W8A8G8_DTYPES,
]
# Canonical rotation config shared by quantized modules and their oracles.
ROTATION_CFG = {
    "rotation_cls": "hadamard",
    "rotation_kwargs": {"block_size": 32, "random_sign": True, "seed": 42},
    "rotation_axes": {
        "weight": {"fwd": [-1], "dgrad": [-1]},
        "act": {"fwd": [-2, -1], "wgrad": [-2, -1]},
        "grad_out": {"dgrad": [-2], "wgrad": [-2]},
    },
}
TWO_AXIS_WEIGHT_ROTATION_CFG = {
    "rotation_cls": "hadamard",
    "rotation_kwargs": {"block_size": 32, "random_sign": True, "seed": 42},
    "rotation_axes": {
        "weight": {"fwd": [-2, -1], "dgrad": [-2, -1]},
        "act": {"fwd": [-1]},
        "grad_out": {"dgrad": [-1]},
    },
}
INPUT_FEATURE_ROTATION_CFG = {
    "rotation_cls": "hadamard",
    "rotation_kwargs": {"block_size": 16, "random_sign": True, "seed": 42},
    "rotation_axes": {
        "weight": {"fwd": [-1], "dgrad": [-1]},
        "act": {"fwd": [-1]},
    },
}
WEIGHT_FEATURE_ROTATION_CFG = {
    "rotation_cls": "hadamard",
    "rotation_kwargs": {"block_size": 16, "random_sign": True, "seed": 42},
    "rotation_axes": {"weight": {"fwd": [-1], "dgrad": [-1]}},
}
FORWARD_ROTATION_CONFIGS = [
    None,
    ROTATION_CFG,
    TWO_AXIS_WEIGHT_ROTATION_CFG,
    INPUT_FEATURE_ROTATION_CFG,
    {
        "rotation_cls": "hadamard",
        "rotation_kwargs": {"block_size": 32, "random_sign": True, "seed": 42},
        "rotation_axes": {"weight": {"fwd": [-2]}},
    },
    WEIGHT_FEATURE_ROTATION_CFG,
]
# worst errors 3.04e-4 forward, 9.12e-4 dgrad, and 7.09e-4 wgrad
LINEAR_REL_TOL = 3e-3
# worst errors 1.316e-3
FP4_4OVER6_FORWARD_REL_TOL = 5e-3
MM_PRECISION_SHAPE = (256, 512, 128)
NVFP4_MM_PRECISION_SHAPE = (32, 32, 16)
MM_PRECISION_DEVICES = ["cpu", "cuda"]
MM_PRECISION_BIASES = [False, True]
COMPILE_SCALE_TRIPLES = scale_combinations([BLOCKWISE1D_128, BLOCKWISE2D_128], 3)
COMPILE_SCALE_TRIPLES.append((TENSORWISE, BLOCKWISE1D_128, ROWWISE))
COMPILE_SCALE_TRIPLES.append((TENSORWISE, TENSORWISE, TENSORWISE))
COMPILE_DTYPES = [
    {"weight": "fp8_e4m3", "act": "fp8_e4m3", "grad_out": "fp8_e5m2"},
    INT4_W8A16_DTYPES,
]
COMPILE_INT4_REL_BOUND = 9.5e-2
# Worst QDQ-oracle relative errors across the full rotation grid are 2.54e-7,
# 6.34e-4, and 5.01e-3. These are 3.94x, 3.95x, and 4.99x margins.
ROTATION_ORACLE_REL_TOL = {
    torch.float32: 1e-6,
    torch.float16: 2.5e-3,
    torch.bfloat16: 2.5e-2,
}


def _axes(cfg, tensor, gemm):
    return tuple(cfg.rotation["rotation_axes"][tensor][gemm])


def _transposed_axes(axes):
    return tuple(-3 - axis for axis in axes)


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("fmt,dtype", PASSTHROUGH_DTYPES)
def test_quantized_mm_passthrough(fmt, dtype, out_dtype):
    """Unquantized matmul preserves operand dtype and adds bias before casting."""
    torch.manual_seed(0)
    a = torch.randn(20, 32, dtype=dtype)
    b = torch.randn(32, 40, dtype=dtype)
    bias = torch.randn(40, dtype=dtype)
    out = quantized_mm(a, b, fmt, fmt, out_dtype, TENSORWISE, TENSORWISE)
    assert out.dtype == out_dtype
    torch.testing.assert_close(out, (a @ b).to(out_dtype), atol=0, rtol=0)
    torch.testing.assert_close(
        quantized_mm(a, b, fmt, fmt, out_dtype, TENSORWISE, TENSORWISE, bias=bias),
        torch.addmm(bias, a, b).to(out_dtype),
        atol=0,
        rtol=0,
    )


def test_quantized_mm_raise_error():
    a = torch.ones(2, 4, device="cpu", dtype=torch.bfloat16)
    b = torch.ones(4, 3, device="cpu", dtype=torch.float16)

    with pytest.raises(ValueError):
        quantized_mm(a, b, "bf16", "fp16", torch.bfloat16, TENSORWISE, TENSORWISE)


@pytest.mark.parametrize("device", MM_PRECISION_DEVICES)
@pytest.mark.parametrize("a_fmt", ALL_FORMATS)
@pytest.mark.parametrize("b_fmt", ALL_FORMATS)
@pytest.mark.parametrize("a_scale,b_scale", SCALE_PAIRS)
@pytest.mark.parametrize("bias", MM_PRECISION_BIASES)
def test_quantized_mm_precision(
    device,
    a_fmt,
    b_fmt,
    a_scale,
    b_scale,
    bias,
):
    """Compare each format pair with its dequantization oracle."""
    has_fp4 = is_fp4(a_fmt) or is_fp4(b_fmt)
    if device == "cpu" and not has_fp4:
        pytest.skip("CPU precision coverage is limited to FP4")
    capability = (10, 0) if uses_fp4_gemm(a_fmt, b_fmt, a_scale) else (8, 9)
    if device == "cuda" and not cuda_capability_at_least(capability):
        pytest.skip(f"CUDA SM{capability[0]}{capability[1]} or newer required")
    shape = NVFP4_MM_PRECISION_SHAPE if has_fp4 else MM_PRECISION_SHAPE
    atol = 2e-5 if has_fp4 else 3e-4
    skip_unsupported_fmt_scale(a_fmt, a_scale)
    skip_unsupported_fmt_scale(b_fmt, b_scale)
    torch.manual_seed(0)
    n_rows, contraction_size, n_columns = shape
    a = torch.randn(n_rows, contraction_size, device=device)
    b = torch.randn(contraction_size, n_columns, device=device)
    bias_t = torch.randn(n_columns, device=device) if bias else None
    out = quantized_mm(
        a,
        b,
        a_fmt,
        b_fmt,
        torch.float32,
        a_scale,
        b_scale,
        bias=bias_t,
    )
    ref = roundtrip(a, -1, a_fmt, a_scale) @ roundtrip(b, -2, b_fmt, b_scale)
    if bias:
        ref = ref + bias_t
    # Full grids peak at 4.58e-5 generic and 5.73e-6 FP4 (6.55x and 3.50x).
    torch.testing.assert_close(
        out,
        ref,
        rtol=0,
        atol=atol,
    )


# fmt: off
# Format pairs bind the expected statistics.
STATS_CASES = [
    ("int8", "int8", False, False, False),
    ("int8", "bf16", True, True, False),
    ("int8", "int8", True, True, True),
    ("fp4_e2m1_4over6", "fp4_e2m1_4over6", True, True, True),
]
# fmt: on


@pytest.mark.parametrize("a_fmt,b_fmt,with_stats,a_folded,b_folded", STATS_CASES)
@pytest.mark.parametrize("a_scale,b_scale", SCALE_PAIRS)
def test_quantized_mm_records_stats(
    a_fmt,
    b_fmt,
    with_stats,
    a_folded,
    b_folded,
    a_scale,
    b_scale,
):
    skip_unsupported_fmt_scale(a_fmt, a_scale)
    skip_unsupported_fmt_scale(b_fmt, b_scale)
    a, b = torch.randn(20, 32), torch.randn(32, 40)
    a_stats = QuantizationStats("act/x", a.device) if with_stats else None
    b_stats = QuantizationStats("weight/x", b.device) if with_stats else None
    unmonitored = quantized_mm(a, b, a_fmt, b_fmt, torch.float32, a_scale, b_scale)
    set_quantization_monitoring_status(True)
    try:
        out = quantized_mm(
            a,
            b,
            a_fmt,
            b_fmt,
            torch.float32,
            a_scale,
            b_scale,
            a_stats=a_stats,
            b_stats=b_stats,
        )
    finally:
        set_quantization_monitoring_status(False)
    torch.testing.assert_close(out, unmonitored, rtol=0, atol=0)
    assert torch.isfinite(out).all()
    if with_stats:
        assert a_stats.numel.item() == (a.numel() if a_folded else 0)
        assert b_stats.numel.item() == (b.numel() if b_folded else 0)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("eval_mode", [False, True])
def test_quantized_linear_from_module(bias, eval_mode):
    source = nn.Linear(64, 32, bias=bias)
    if eval_mode:
        source.eval()
    q = QuantizedLinear.from_module(
        source, rule({"weight": "fp8_e4m3", "act": "fp8_e4m3", "grad_out": "fp8_e5m2"})
    )
    assert torch.equal(q.weight, source.weight) and q.weight.requires_grad
    assert not q.quantization_enabled
    assert q.training is not eval_mode  # preserve the source mode
    if bias:
        assert torch.equal(q.bias, source.bias)
    else:
        assert q.bias is None


ENABLED_AFTER_STEPS = [0, 2]
QUANTIZATION_ENABLED = [False, True]


@pytest.mark.parametrize("enabled_after_steps", ENABLED_AFTER_STEPS)
@pytest.mark.parametrize("enabled", QUANTIZATION_ENABLED)
def test_quantized_linear_forward_enabled_after_steps(enabled_after_steps, enabled):
    torch.manual_seed(0)
    cfg = TrainConfig(
        training=TrainingConfig(mixed_precision="no"),
        quantization=QuantizationConfig(
            **{
                "enabled": True,
                "enabled_after_steps": enabled_after_steps,
                "dtype": INT4_W8A16_DTYPES,
            }
        ),
    ).quantization
    q = QuantizedLinear.from_module(nn.Linear(4, 3), cfg)
    if enabled:
        enable_quantization(q)
    assert q.quantization_enabled is enabled

    x = torch.randn(2, 4, requires_grad=True)
    q.eval()
    assert torch.equal(q(x), F.linear(x, q.weight, q.bias))
    q.train()
    out = q(x)
    out.square().sum().backward()
    if enabled:
        assert not torch.equal(out, F.linear(x, q.weight, q.bias))
        return

    ref_x = x.detach().clone().requires_grad_()
    ref_weight = q.weight.detach().clone().requires_grad_()
    ref_bias = q.bias.detach().clone().requires_grad_()
    ref = F.linear(ref_x, ref_weight, ref_bias)
    ref.square().sum().backward()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
    torch.testing.assert_close(q.weight.grad, ref_weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(q.bias.grad, ref_bias.grad, rtol=0, atol=0)


@cuda_sm89_or_newer
@pytest.mark.parametrize("rotation_cfg", FORWARD_ROTATION_CONFIGS)
@pytest.mark.parametrize("scale_pair", SCALE_PAIRS)
@pytest.mark.parametrize("dtype", LINEAR_FORWARD_DTYPES)
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("compute_dtype", OUT_DTYPES)
def test_quantized_linear_forward_precision(
    dtype,
    scale_pair,
    bias,
    rotation_cfg,
    compute_dtype,
):
    """Match quantized forward results to direct and restored QDQ oracles."""
    act_scale, weight_scale = scale_pair
    skip_unsupported_dtype_scale(dtype, act_scale)
    skip_unsupported_dtype_scale(dtype, weight_scale)
    act_fmt, weight_fmt = (
        operand_fmt(dtype, "act", "fwd"),
        operand_fmt(dtype, "weight", "fwd"),
    )
    if uses_fp4_gemm(act_fmt, weight_fmt, act_scale) and not cuda_capability_at_least(
        (10, 0)
    ):
        pytest.skip("fused FP4 requires CUDA SM100 or newer")
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=bias).cuda().to(compute_dtype)
    cfg = rule(
        dtype,
        {
            "weight": weight_scale,
            "act": act_scale,
            "grad_out": act_scale,
        },
        rotation=rotation_cfg,
    )
    q = QuantizedLinear.from_module(lin, cfg, rotation=build_rotation(rotation_cfg))
    enable_quantization(q)
    x = torch.randn(2, 128, 256, device="cuda", dtype=compute_dtype)

    out = q(x)
    x2d = x.flatten(0, -2)
    act_axes = _axes(cfg, "act", "fwd")
    weight_axes = _axes(cfg, "weight", "fwd")
    assert out.shape == (2, 128, 128) and out.dtype == compute_dtype
    tolerance = LINEAR_REL_TOL
    if "fp4_e2m1_4over6" in (act_fmt, weight_fmt) and uses_fp4_gemm(
        act_fmt, weight_fmt, act_scale
    ):
        tolerance = FP4_4OVER6_FORWARD_REL_TOL
    if (-1 in act_axes) == (-1 in weight_axes):
        ref2d = mm_ref(
            apply_rotation_on_axes(x2d, q.rotation, act_axes),
            apply_rotation_on_axes(lin.weight, q.rotation, weight_axes).t(),
            act_fmt,
            weight_fmt,
            act_scale,
            weight_scale,
        ).to(x.dtype)
        if q.rotation is not None and -2 in act_axes:
            ref2d = q.rotation.inverse(ref2d, -2)
        if q.rotation is not None and -2 in weight_axes:
            ref2d = q.rotation.inverse(ref2d, -1)
        if bias:
            ref2d = ref2d + lin.bias.to(ref2d.dtype)
        ref = ref2d.to(compute_dtype).unflatten(0, x.shape[:-1])
        assert rel(out, ref) < tolerance

    if q.rotation is not None:
        transposed_weight_axes = _transposed_axes(weight_axes)
        ref_a = roundtrip(
            apply_rotation_on_axes(x2d, q.rotation, act_axes),
            -1,
            act_fmt,
            resolve_scale(cfg.scale, "act"),
        ).to(x.dtype)
        ref_b = roundtrip(
            apply_rotation_on_axes(lin.weight.t(), q.rotation, transposed_weight_axes),
            -2,
            weight_fmt,
            resolve_scale(cfg.scale, "weight"),
        ).to(x.dtype)
        for axis in reversed(act_axes):
            ref_a = q.rotation.inverse(ref_a, axis)
        for axis in reversed(transposed_weight_axes):
            ref_b = q.rotation.inverse(ref_b, axis)
        ref2d = ref_a @ ref_b
        if bias:
            ref2d = ref2d + lin.bias.to(ref2d.dtype)
        ref = ref2d.to(compute_dtype).unflatten(0, x.shape[:-1])
        assert rel(out, ref) < ROTATION_ORACLE_REL_TOL[compute_dtype]


# Keep unaligned tokens when no token axis is rotated.
N_TOKENS = [256, 250]
BACKWARD_ROTATION_CONFIGS = [
    None,
    {
        "rotation_cls": "hadamard",
        "rotation_kwargs": {"block_size": 32, "random_sign": True, "seed": 42},
        "rotation_axes": {
            "act": {"wgrad": [-2]},
            "grad_out": {"wgrad": [-2]},
        },
    },
    ROTATION_CFG,
    TWO_AXIS_WEIGHT_ROTATION_CFG,
    INPUT_FEATURE_ROTATION_CFG,
    WEIGHT_FEATURE_ROTATION_CFG,
]


@cuda_sm89_or_newer
@pytest.mark.parametrize("rotation_config", BACKWARD_ROTATION_CONFIGS)
@pytest.mark.parametrize("dtype", LINEAR_BACKWARD_DTYPES)
@pytest.mark.parametrize("act_scale,weight_scale,grad_out_scale", SCALE_TRIPLES)
@pytest.mark.parametrize("n_tokens", N_TOKENS)
@pytest.mark.parametrize("bias", [False, True])
def test_quantized_linear_backward_precision(
    dtype,
    act_scale,
    weight_scale,
    grad_out_scale,
    n_tokens,
    bias,
    rotation_config,
):
    """Backward matches unrotated and tensor-rotation axis oracles."""
    if (
        rotation_config is not None
        and any(
            -2 in axes
            for tensor, gemms in rotation_config["rotation_axes"].items()
            if tensor in ("act", "grad_out")
            for axes in gemms.values()
        )
        and n_tokens % rotation_config["rotation_kwargs"]["block_size"]
    ):
        pytest.skip("Token rotation requires a multiple of the rotation block size")
    skip_unsupported_dtype_scale(dtype, act_scale)
    skip_unsupported_dtype_scale(dtype, weight_scale)
    skip_unsupported_dtype_scale(dtype, grad_out_scale)
    fwd_uses_fused_fp4 = uses_fp4_gemm(
        operand_fmt(dtype, "act", "fwd"), operand_fmt(dtype, "weight", "fwd"), act_scale
    )
    dgrad_uses_fused_fp4 = uses_fp4_gemm(
        operand_fmt(dtype, "grad_out", "dgrad"),
        operand_fmt(dtype, "weight", "dgrad"),
        grad_out_scale,
    )
    wgrad_uses_fused_fp4 = uses_fp4_gemm(
        operand_fmt(dtype, "grad_out", "wgrad"),
        operand_fmt(dtype, "act", "wgrad"),
        grad_out_scale,
    )
    if (
        fwd_uses_fused_fp4 or dgrad_uses_fused_fp4 or wgrad_uses_fused_fp4
    ) and not cuda_capability_at_least((10, 0)):
        pytest.skip("fused FP4 requires CUDA SM100 or newer")
    wgrad_uses_fp4 = is_fp4(operand_fmt(dtype, "act", "wgrad")) or is_fp4(
        operand_fmt(dtype, "grad_out", "wgrad")
    )
    if wgrad_uses_fp4 and n_tokens % 16:
        pytest.skip("FP4 Wgrad requires a contraction extent divisible by 16")
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=bias).cuda().to(torch.bfloat16)
    if bias:
        lin.bias = nn.Parameter(lin.bias.float())
    cfg = rule(
        dtype,
        {
            "weight": weight_scale,
            "act": act_scale,
            "grad_out": grad_out_scale,
        },
        rotation=rotation_config,
    )
    q = QuantizedLinear.from_module(lin, cfg, rotation=build_rotation(rotation_config))
    enable_quantization(q)

    x = torch.randn(
        2, n_tokens // 2, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    out = q(x)
    g = torch.randn_like(out)
    out.backward(g)

    g2d, x2d = g.flatten(0, -2), x.detach().flatten(0, -2)
    act_wgrad_axes = _axes(cfg, "act", "wgrad")
    weight_dgrad_axes = _axes(cfg, "weight", "dgrad")
    grad_out_dgrad_axes = _axes(cfg, "grad_out", "dgrad")
    grad_out_wgrad_axes = _axes(cfg, "grad_out", "wgrad")
    rotated_g = apply_rotation_on_axes(g2d, q.rotation, grad_out_dgrad_axes)
    rotated_weight = apply_rotation_on_axes(lin.weight, q.rotation, weight_dgrad_axes)
    dx_ref = mm_ref(
        rotated_g,
        rotated_weight,
        operand_fmt(dtype, "grad_out", "dgrad"),
        operand_fmt(dtype, "weight", "dgrad"),
        grad_out_scale,
        weight_scale,
    )
    dx_ref = dx_ref.to(x.dtype)
    if q.rotation is not None and -2 in grad_out_dgrad_axes:
        dx_ref = q.rotation.inverse(dx_ref, -2)
    if q.rotation is not None and -1 in weight_dgrad_axes:
        dx_ref = q.rotation.inverse(dx_ref, -1)
    dw_ref = mm_ref(
        apply_rotation_on_axes(g2d, q.rotation, grad_out_wgrad_axes).t(),
        apply_rotation_on_axes(x2d, q.rotation, act_wgrad_axes),
        operand_fmt(dtype, "grad_out", "wgrad"),
        operand_fmt(dtype, "act", "wgrad"),
        grad_out_scale,
        act_scale,
    )
    dw_ref = dw_ref.to(x.dtype)
    if q.rotation is not None and -1 in grad_out_wgrad_axes:
        dw_ref = q.rotation.inverse(dw_ref, -1)
    if q.rotation is not None and -1 in act_wgrad_axes:
        dw_ref = q.rotation.inverse(dw_ref, -1)
    expected = [
        (x.grad, dx_ref.unflatten(0, x.shape[:-1])),
        (q.weight.grad, dw_ref),
    ]
    likes = (x, q.weight)
    for (grad, ref), like in zip(expected, likes):
        assert torch.isfinite(grad).all()
        assert grad.dtype == like.dtype
        assert grad.shape == like.shape
        # Compare in the gradient's master dtype.
        assert rel(grad, ref.to(grad.dtype)) < LINEAR_REL_TOL
    if (
        not act_wgrad_axes
        and not grad_out_wgrad_axes
        and not is_quantized(operand_fmt(dtype, "act", "wgrad"))
        and not is_quantized(operand_fmt(dtype, "grad_out", "wgrad"))
    ):
        torch.testing.assert_close(q.weight.grad, g2d.t() @ x2d, atol=0, rtol=0)
    if bias:
        assert q.bias.grad.dtype == torch.float32
        assert q.bias.grad.shape == q.bias.shape
        torch.testing.assert_close(
            q.bias.grad,
            g2d.sum(0, dtype=torch.float32),
            atol=0,
            rtol=0,
        )


# Stochastic-rounding targets and consuming GEMMs.
SR_CASES = [
    ("weight", ("fwd", "dgrad")),
    ("act", ("fwd", "wgrad")),
    ("grad_out", ("dgrad", "wgrad")),
]


@cuda_sm89_or_newer
@pytest.mark.parametrize("enable_sr", [False, True])
@pytest.mark.parametrize("tensor,gemms", SR_CASES)
def test_quantized_linear_stochastic_rounding(tensor, gemms, enable_sr):
    """SR affects only the GEMMs consuming the selected tensor."""
    torch.manual_seed(0)
    lin = nn.Linear(128, 96, bias=False).cuda().to(torch.bfloat16)
    cfg = rule(
        FP8_E4M3_W8A8_E5M2_G8_DTYPES, None, {tensor: "SR" if enable_sr else "RNE"}
    )
    q = QuantizedLinear.from_module(lin, cfg)
    enable_quantization(q)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(64, 96, device="cuda", dtype=torch.bfloat16)

    def step():
        q.zero_grad(set_to_none=True)
        x.grad = None
        out = q(x)
        out.backward(g)
        return {
            "fwd": out.detach().clone(),
            "wgrad": q.weight.grad.clone(),
            "dgrad": x.grad.clone(),
        }

    first, second = step(), step()
    stochastic = gemms if enable_sr else ()
    for gemm, got in first.items():
        assert torch.equal(got, second[gemm]) is (gemm not in stochastic)


@cuda_sm89_or_newer
def test_quantized_linear_autocast():
    torch.manual_seed(0)
    rotation_cfg = {
        "rotation_cls": "hadamard",
        "rotation_kwargs": {"block_size": 128, "random_sign": True, "seed": 42},
        "rotation_axes": {
            "weight": {"fwd": [-1], "dgrad": [-1]},
            "act": {"fwd": [-1]},
        },
    }
    lin = nn.Linear(128, 96, bias=False).cuda().to(torch.float32)
    q = QuantizedLinear.from_module(
        lin,
        rule(INT4_W8A16_DTYPES, rotation=rotation_cfg),
        rotation=build_rotation(rotation_cfg),
    )
    enable_quantization(q)
    x = torch.randn(64, 128, device="cuda", dtype=torch.float32, requires_grad=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = q(x)
    assert out.dtype == torch.bfloat16  # follows autocast
    out.square().mean().backward()
    assert q.weight.grad.dtype == torch.float32  # grad matches the fp32 master
    assert torch.isfinite(q.weight.grad).all()


@cuda_sm89_or_newer
@pytest.mark.parametrize("with_stats", [False, True])
@pytest.mark.parametrize("rotation_cfg", [None, ROTATION_CFG])
@pytest.mark.parametrize("act_scale,weight_scale,grad_out_scale", COMPILE_SCALE_TRIPLES)
@pytest.mark.parametrize("dtype", COMPILE_DTYPES)
def test_quantized_linear_compiles_fullgraph(
    dtype,
    rotation_cfg,
    act_scale,
    weight_scale,
    grad_out_scale,
    with_stats,
):
    torch.manual_seed(0)
    lin = nn.Linear(256, 128, bias=False).cuda().to(torch.bfloat16)
    cfg = rule(
        dtype,
        {
            "weight": weight_scale,
            "act": act_scale,
            "grad_out": grad_out_scale,
        },
        rotation=rotation_cfg,
    )
    eager = QuantizedLinear.from_module(lin, cfg, rotation=build_rotation(rotation_cfg))
    compiled = QuantizedLinear.from_module(
        lin, cfg, rotation=build_rotation(rotation_cfg)
    )
    for module in (eager, compiled):
        enable_quantization(module)
        if with_stats:
            apply_quantization_monitoring(module)
    eager_x = torch.randn(
        64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    compiled_x = eager_x.detach().clone().requires_grad_()

    set_quantization_monitoring_status(with_stats)
    try:
        eager_out = eager(eager_x)
        eager_out.square().mean().backward()
        torch.compiler.reset()
        compiled_out = torch.compile(compiled, fullgraph=True)(compiled_x)
        compiled_out.square().mean().backward()
    finally:
        set_quantization_monitoring_status(False)
        torch.compiler.reset()

    for compiled_tensor, eager_tensor in (
        (compiled_out, eager_out),
        (compiled_x.grad, eager_x.grad),
        (compiled.weight.grad, eager.weight.grad),
    ):
        if dtype == INT4_W8A16_DTYPES:
            assert rel(compiled_tensor, eager_tensor) < COMPILE_INT4_REL_BOUND
        else:
            assert torch.equal(compiled_tensor, eager_tensor)
    assert compiled_out.shape == (64, 128) and torch.isfinite(compiled_out).all()
    assert (
        compiled.weight.grad is not None and torch.isfinite(compiled.weight.grad).all()
    )
    assert compiled_x.grad is not None and torch.isfinite(compiled_x.grad).all()
    if with_stats:
        assert eager.quant_stats.keys() == compiled.quant_stats.keys()
        numel_by_tensor = {
            "weight": lin.weight.numel(),
            "act": eager_x.numel(),
            "grad_out": eager_out.numel(),
        }
        for key, eager_stats in eager.quant_stats.items():
            compiled_stats = compiled.quant_stats[key]
            tensor = key.rsplit("/", maxsplit=1)[1]
            numel = numel_by_tensor[tensor]
            assert eager_stats.numel.item() == compiled_stats.numel.item() == numel
            assert torch.equal(compiled_stats.under, eager_stats.under)
            assert torch.equal(compiled_stats.nonzero, eager_stats.nonzero)


MODEL_LAYER_INDICES = [None, [1]]


@cuda_sm89_or_newer
@pytest.mark.parametrize("layer_idx", MODEL_LAYER_INDICES)
def test_quantized_linear_trains_a_full_model(layer_idx):
    """Run a training step through a quantized TransformerLM."""
    config = TrainConfig(
        max_seq_len=64,
        model=ModelConfig(
            d_model=64,
            n_layers=2,
            vocab_size=128,
            attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2}}],
            mlp=[
                {
                    "mlp_cls": "dense",
                    "mlp_kwargs": {
                        "activation_cls": "swiglu",
                    },
                }
            ],
            norm_cls="rmsnorm",
            pos_emb_cls="rope",
        ),
        training=TrainingConfig(mixed_precision="bf16"),
        quantization=QuantizationConfig(
            **{
                "enabled": True,
                "layer_idx": layer_idx,
                "dtype": {
                    "weight": "fp8_e4m3",
                    "act": "fp8_e4m3",
                    "grad_out": "fp8_e5m2",
                },
            }
        ),
    )
    model = build_model(config)
    apply_quantization(model, config)
    enable_quantization(model)
    model.cuda().to(torch.bfloat16)
    for index, block in enumerate(model.blocks):
        expected = layer_idx is None or index in layer_idx
        assert isinstance(block.attn.q_proj, QuantizedLinear) is expected
        assert isinstance(block.mlp.down_proj, QuantizedLinear) is expected

    ids = torch.randint(0, 128, (2, 64), device="cuda")
    position_ids = torch.arange(64, device="cuda").unsqueeze(0).expand(2, 64)
    attn_masks = [None] * config.model.n_layers
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, position_ids, attn_masks).logits
        loss = logits.float().log_softmax(-1).mean().neg()
    loss.backward()

    assert torch.isfinite(loss).item()
    weight = next(m.weight for m in model.modules() if isinstance(m, QuantizedLinear))
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
