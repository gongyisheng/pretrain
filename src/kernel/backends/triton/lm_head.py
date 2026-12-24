import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from src.kernel.registry import register_kernel
from src.kernel.spec import cuda


def _prune_cross_entropy_configs(configs, named_args, grid=None, warmup=None):
    width = triton.next_power_of_2(named_args["vocab_size"])
    width = min(max(width, 256), 16384)
    return [
        config for config in configs if width // 4 <= config.kwargs["BLOCK"] <= width
    ]


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": block}, num_warps=warps)
        for block, warps in [
            (128, 1),
            (256, 2),
            (512, 2),
            (1024, 1),
            (2048, 4),
            (4096, 4),
            (8192, 8),
            (8192, 16),
            (16384, 8),
        ]
    ],
    key=["vocab_size", "SMOOTHING", "COMPUTE_GRADS"],
    prune_configs_by={"early_config_prune": _prune_cross_entropy_configs},
    restore_value=["logits"],
)
@triton.jit
def _cross_entropy_kernel(
    logits,
    labels,
    losses,
    vocab_size,
    SMOOTHING: tl.constexpr,
    COMPUTE_GRADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(labels + row)
    scores = logits + row.to(tl.int64) * vocab_size
    columns = tl.arange(0, BLOCK)
    # Online log-sum-exp in FP32, including for vocabularies wider than one tile.
    maximum = -float("inf")
    denominator = 0.0
    total = 0.0
    for start in range(0, vocab_size, BLOCK):
        indices = start + columns
        mask = indices < vocab_size
        values = tl.load(scores + indices, mask, other=-float("inf"))
        values = values.to(tl.float32)
        next_max = tl.maximum(maximum, tl.max(values, 0))
        denominator *= tl.exp(maximum - next_max)
        denominator += tl.sum(tl.exp(values - next_max), 0)
        maximum = next_max
        if SMOOTHING > 0.0:
            total += tl.sum(tl.where(mask, values, 0.0), 0)
    valid = target != -100
    in_bounds = (target >= 0) & (target < vocab_size)
    target_logit = tl.load(scores + target, in_bounds, other=0.0)
    target_logit = target_logit.to(tl.float32)
    loss = (maximum - target_logit) + tl.log(denominator)
    if SMOOTHING > 0.0:
        loss += SMOOTHING * (target_logit - total / vocab_size)
    tl.store(losses + row, tl.where(valid, loss, 0.0))
    if not COMPUTE_GRADS:
        return

    # The projection buffer is private to this chunk. Reuse it for d(sum CE)/dlogits.
    for start in range(0, vocab_size, BLOCK):
        indices = start + columns
        mask = indices < vocab_size
        values = tl.load(scores + indices, mask, other=0.0)
        values = values.to(tl.float32)
        grad = tl.exp(values - maximum) / denominator
        grad -= tl.where(indices == target, 1.0 - SMOOTHING, 0.0)
        if SMOOTHING > 0.0:
            grad -= SMOOTHING / vocab_size
        tl.store(scores + indices, tl.where(valid, grad, 0.0), mask)


# Keep the chunk loop opaque to Inductor so it cannot unroll it or retain logits.
@torch.library.custom_op("jit_kernel::fused_linear_cross_entropy", mutates_args=())
def _fused_linear_cross_entropy_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    bias: torch.Tensor | None,
    label_smoothing: float,
    chunk_size: int,
    compute_grads: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size = weight.size(0)
    torch._assert_async(
        ((labels == -100) | ((labels >= 0) & (labels < vocab_size))).all(),
        "target out of bounds",
    )
    losses = hidden.new_empty(labels.shape, dtype=torch.float32)
    if compute_grads:
        grad_hidden = torch.empty_like(hidden, dtype=torch.float32)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        grad_bias = losses.new_zeros(vocab_size if bias is not None else 0)
    with torch.cuda.device(hidden.device):
        for start in range(0, labels.numel(), chunk_size):
            chunk = hidden[start : start + chunk_size]
            logits = F.linear(chunk, weight, bias)
            _cross_entropy_kernel[(len(chunk),)](
                logits,
                labels[start:],
                losses[start:],
                vocab_size,
                label_smoothing,
                compute_grads,
            )

            if not compute_grads:
                del logits
                continue

            torch.mm(
                logits,
                weight,
                out_dtype=torch.float32,
                out=grad_hidden[start : start + chunk_size],
            )
            torch.addmm(
                grad_weight,
                logits.T,
                chunk,
                out_dtype=torch.float32,
                out=grad_weight,
            )
            if bias is not None:
                grad_bias.add_(logits.sum(dim=0, dtype=torch.float32))
            del logits
    if not compute_grads:
        return (
            losses.sum(),
            losses.new_empty(0),
            losses.new_empty(0),
            losses.new_empty(0),
        )
    return losses.sum(), grad_hidden, grad_weight, grad_bias


# used by torch.compile
@_fused_linear_cross_entropy_forward.register_fake
def _fused_linear_cross_entropy_fake(
    hidden, weight, labels, bias, label_smoothing, chunk_size, compute_grads
):
    loss = hidden.new_empty((), dtype=torch.float32)
    if not compute_grads:
        return loss, loss.new_empty(0), loss.new_empty(0), loss.new_empty(0)
    return (
        loss,
        torch.empty_like(hidden, dtype=torch.float32),
        torch.empty_like(weight, dtype=torch.float32),
        hidden.new_empty(
            weight.size(0) if bias is not None else 0, dtype=torch.float32
        ),
    )


class _FusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden, weight, labels, bias, label_smoothing, chunk_size, compute_grads
    ):
        # Autocast the projection operands while retaining FP32 parameter gradients.
        if torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            hidden = hidden.to(dtype)
            weight = weight.to(dtype)
            if bias is not None:
                bias = bias.to(dtype)
        loss, grad_hidden, grad_weight, grad_bias = _fused_linear_cross_entropy_forward(
            hidden, weight, labels, bias, label_smoothing, chunk_size, compute_grads
        )
        count = (labels != -100).sum()
        if compute_grads:
            ctx.save_for_backward(grad_hidden, grad_weight, grad_bias, count)
        return loss / count

    @staticmethod
    def backward(ctx, grad_loss):
        grad_hidden, grad_weight, grad_bias, count = ctx.saved_tensors
        # Normalize after the matmuls to keep small FP16 gradients representable.
        scale = grad_loss / count.clamp_min(1)
        return (
            grad_hidden * scale,
            grad_weight * scale,
            None,
            grad_bias * scale if ctx.needs_input_grad[3] else None,
            None,
            None,
            None,
        )


@register_kernel(
    op="fused_linear_cross_entropy",
    backend="triton",
    build="jit",
    autograd=True,
    capabilities=frozenset({cuda()}),
)
def fused_linear_cross_entropy(
    hidden, weight, labels, bias, label_smoothing, chunk_size
):
    return _FusedLinearCrossEntropy.apply(
        hidden,
        weight,
        labels,
        bias,
        label_smoothing,
        chunk_size,
        torch.is_grad_enabled(),
    )
