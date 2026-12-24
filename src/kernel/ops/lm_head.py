import torch

import src.kernel.backends.eager  # noqa: F401
import src.kernel.backends.triton  # noqa: F401
from src.kernel.selector import dispatch


def fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    bias: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    chunk_size: int = 2048,
    backend: str | None = None,
) -> torch.Tensor:
    """Mean next-token CE, ignoring -100. CUDA bounds logits to chunk_size tokens."""
    if hidden.ndim < 2 or labels.shape != hidden.shape[:-1]:
        raise ValueError("labels must match the token dimensions of hidden")
    if weight.ndim != 2 or weight.size(1) != hidden.size(-1) or not weight.size(0):
        raise ValueError("weight must have shape (vocab_size, hidden_size)")
    if bias is not None and bias.shape != (weight.size(0),):
        raise ValueError("bias must have one entry per class")
    if labels.dtype != torch.long:
        raise ValueError("labels must be int64")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not 0 <= label_smoothing <= 1:
        raise ValueError("label_smoothing must be in [0, 1]")
    tensors = (hidden, weight) if bias is None else (hidden, weight, bias)
    if any(t.device != hidden.device for t in (*tensors, labels)):
        raise ValueError("all inputs must be on the same device")
    if any(
        t.dtype not in (torch.float32, torch.float16, torch.bfloat16) for t in tensors
    ):
        raise ValueError("expected float32, float16 or bfloat16")
    autocast = torch.is_autocast_enabled(hidden.device.type)
    if not autocast and any(t.dtype != hidden.dtype for t in tensors):
        raise ValueError("hidden, weight and bias must have the same dtype")

    loss = dispatch(
        "fused_linear_cross_entropy",
        (
            hidden.flatten(0, -2),
            weight,
            labels.flatten().contiguous(),
            bias,
            label_smoothing,
            chunk_size,
        ),
        {},
        backend,
        device=hidden.device,
    )
    return loss if autocast else loss.to(hidden.dtype)
