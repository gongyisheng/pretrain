import pytest
import torch

from src.kernel.ops.lm_head import fused_linear_cross_entropy
from tests.fast.helper import cuda_only

pytestmark = cuda_only

GRAD_ATOL = {
    torch.float32: 2e-7,
    torch.float16: 5e-4,
    torch.bfloat16: 4e-3,
}
DTYPES = list(GRAD_ATOL)
VOCAB_SIZES = [37, 50304]
SMOOTHING = [0.0, 0.1]
MASKS = ["none", "partial", "all"]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("vocab_size", VOCAB_SIZES)
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("smoothing", SMOOTHING)
@pytest.mark.parametrize("mask", MASKS)
def test_fused_linear_cross_entropy_precision(
    dtype, autocast, vocab_size, with_bias, smoothing, mask
):
    if autocast and dtype == torch.float32:
        pytest.skip("CUDA autocast requires float16 or bfloat16")
    torch.manual_seed(17)
    input_dtype = torch.float32 if autocast else dtype
    hidden = torch.randn(2, 7, 32, dtype=input_dtype, requires_grad=True)
    weight = (torch.randn(vocab_size, 32, dtype=input_dtype) * 0.2).requires_grad_()
    bias = (
        torch.randn(vocab_size, dtype=input_dtype, requires_grad=True)
        if with_bias
        else None
    )
    labels = torch.randint(0, vocab_size, (2, 7))
    if mask == "partial":
        labels[0, :6] = -100
        labels[1, 2] = -100
    elif mask == "all":
        labels.fill_(-100)

    arguments = (hidden, weight, labels, bias, smoothing)
    with torch.autocast("cuda", dtype=dtype, enabled=autocast):
        expected = fused_linear_cross_entropy(*arguments, chunk_size=5, backend="eager")
        actual = fused_linear_cross_entropy(*arguments, chunk_size=5, backend="triton")
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=0, equal_nan=True)

    inputs = (hidden, weight, bias) if with_bias else (hidden, weight)
    scale = 65536.0 if autocast else 0.375
    gradients = torch.autograd.grad(actual * scale, inputs)
    reference = torch.autograd.grad(expected * scale, inputs)
    atol = GRAD_ATOL[dtype] * scale if autocast else GRAD_ATOL[dtype]
    for gradient, target in zip(gradients, reference):
        torch.testing.assert_close(gradient, target, atol=atol, rtol=0)
        if mask == "all":
            assert torch.count_nonzero(gradient) == 0
    assert torch.count_nonzero(gradients[0][labels == -100]) == 0


def test_fused_linear_cross_entropy_compile():
    torch.manual_seed(17)
    hidden = torch.randn(2, 8, 32, requires_grad=True)
    weight = (torch.randn(50304, 32) * 0.2).requires_grad_()
    labels = torch.randint(0, 50304, (2, 8))
    compiled = torch.compile(fused_linear_cross_entropy, fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = fused_linear_cross_entropy(
            hidden, weight, labels, chunk_size=5, backend="triton"
        )
        actual = compiled(hidden, weight, labels, chunk_size=5, backend="triton")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    inputs = (hidden, weight)
    scale = 65536.0
    gradients = torch.autograd.grad(actual * scale, inputs)
    reference = torch.autograd.grad(expected * scale, inputs)
    torch.testing.assert_close(gradients, reference, atol=0, rtol=0)
