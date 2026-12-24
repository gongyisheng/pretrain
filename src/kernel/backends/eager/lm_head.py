import torch.nn.functional as F

from src.kernel.registry import register_kernel


@register_kernel(
    op="fused_linear_cross_entropy",
    backend="eager",
    build="eager",
    autograd=True,
    reference=True,
)
def fused_linear_cross_entropy(
    hidden, weight, labels, bias, label_smoothing, chunk_size
):
    logits = F.linear(hidden, weight, bias)
    return F.cross_entropy(logits.float(), labels, label_smoothing=label_smoothing)
