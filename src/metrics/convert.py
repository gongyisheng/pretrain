import torch

from src.metrics.activation import ActivationStats
from src.metrics.quant import QuantizationStats
from src.model.transformer import TransformerLM
from src.quant.constants import GEMM_OPS_BY_TENSOR
from src.quant.linear import QuantizedLinear
from src.quant.moe import QuantizedSparseMoEBlock
from src.quant.utils import is_quantized


def apply_activation_monitoring(model) -> None:
    """Attach activation stats and hooks to every Linear; call before compile."""
    # list() avoids mutation while modules() traverses the tree.
    model = getattr(model, "_orig_mod", model)
    for module in list(model.modules()):
        if isinstance(module, torch.nn.Linear):
            # Match the weight device; default-device allocation may be elsewhere.
            module.add_module("act_stats", ActivationStats(module.weight.device))
            if isinstance(model, TransformerLM) and module is model.lm_head:
                # Fused CE reads the final norm output without calling the head.
                model.ln_f.register_forward_hook(module.act_stats.hook)
            else:
                module.register_forward_pre_hook(module.act_stats.hook)


def _operand_stats(prefix, cfg, device):
    """Create one accumulator per quantized GEMM operand for a site."""
    return {
        f"{op}/{tensor}": QuantizationStats(f"{op}/{tensor}/{prefix}", device)
        for tensor, ops in GEMM_OPS_BY_TENSOR.items()
        for op in ops
        if is_quantized(cfg.dtype[tensor][op])
    }


def _register(module, sites):
    """Register accumulators as children for reset/read traversal.

    Keep the dict for runtime GEMM lookup: ModuleDict lacks `.get`, while
    ModuleList exposes the modules to traversal.
    """
    module.add_module("_quant_stats", torch.nn.ModuleList(sites))


def apply_quantization_monitoring(model) -> None:
    """Attach quantization stats to every quantized site; call before compile.

    Each site keeps a `quant_stats` dict passed to its autograd Function as a
    non-tensor argument. Module hooks cannot see the operands inside Linear's
    Function or the routing inside a block's forward.
    """
    for name, module in getattr(model, "_orig_mod", model).named_modules():
        cfg = getattr(module, "quantization_config", None)
        if isinstance(module, QuantizedLinear):
            module.quant_stats = _operand_stats(name, cfg, module.weight.device)
            _register(module, module.quant_stats.values())
        elif isinstance(module, QuantizedSparseMoEBlock):
            device = next(module.parameters()).device
            projections = ("gate", "up", "down") if module.gated else ("up", "down")
            module.quant_stats = {
                projection: _operand_stats(f"{name}.expert_{projection}", cfg, device)
                for projection in projections
            }
            _register(
                module,
                [s for sites in module.quant_stats.values() for s in sites.values()],
            )
