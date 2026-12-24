import math
import re
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from src.utils.config import TrainConfig


def _is_matrix(name: str, param: torch.nn.Parameter) -> bool:
    """Exclude bias vectors even when experts stack them in a 2-D tensor."""
    return param.ndim >= 2 and "bias" not in name


def is_hidden_matrix(name: str, param: torch.nn.Parameter) -> bool:
    """Select hidden weight matrices, including stacked expert weights."""
    return _is_matrix(name, param) and not any(
        part in name for part in ("emb", "lm_head")
    )


def _is_hidden_matrix_group(param_group: dict) -> bool:
    names = param_group.get("param_names")
    return all(
        is_hidden_matrix(names[index] if names is not None else "", param)
        for index, param in enumerate(param_group["params"])
    )


class AdamWOptimizer(torch.optim.AdamW):
    """Keep adam_eps for training and eps for PyTorch's AdamW step."""

    family = "adam"

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        adam_eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        maximize: bool = False,
        foreach: bool | None = None,
        capturable: bool = False,
        differentiable: bool = False,
        fused: bool | None = None,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=adam_eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            maximize=maximize,
            foreach=foreach,
            capturable=capturable,
            differentiable=differentiable,
            fused=fused,
        )
        self.defaults["adam_eps"] = adam_eps

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        param_group.setdefault("adam_eps", self.defaults["eps"])
        param_group["eps"] = param_group["adam_eps"]


class AdamCOptimizer(AdamWOptimizer):
    """AdamC with corrected decay for selected groups. https://arxiv.org/abs/2506.02285"""

    @torch.no_grad()
    def step(self, closure=None):
        original_weight_decays = []
        try:
            for group in self.param_groups:
                if not group.get("use_corrected_weight_decay", False):
                    continue
                if group["lr"] == 0.0:
                    continue
                original_weight_decays.append((group, group["weight_decay"]))
                group["weight_decay"] *= group["lr"] / group["max_lr"]
            return super().step(closure)
        finally:
            for group, weight_decay in original_weight_decays:
                group["weight_decay"] = weight_decay


def _hyperball_step(
    param: torch.Tensor,
    direction: torch.Tensor,
    radius: torch.Tensor,
    lr: float,
    hyperball_eps: float,
    hyperball_norms: dict | None,
    dims: tuple[int, ...] = (-2, -1),
) -> None:
    direction = direction.to(dtype=radius.dtype)
    direction_norm = direction.norm(p=2, dim=dims, keepdim=True)
    direction = direction / direction_norm.clamp_min(hyperball_eps)
    unprojected = param.to(dtype=radius.dtype) - lr * radius * direction
    unprojected_norm = unprojected.norm(p=2, dim=dims, keepdim=True)
    if hyperball_norms is not None:
        hyperball_norms[param] = direction_norm, unprojected_norm
    projected = radius * unprojected / unprojected_norm.clamp_min(hyperball_eps)
    param.copy_(
        torch.where((direction_norm > 0) & (unprojected_norm > 0), projected, param)
    )


class AdamHOptimizer(torch.optim.Adam):
    """Adam on fixed Frobenius spheres. https://arxiv.org/abs/2606.16899"""

    family = "adam"
    selects_matrix = staticmethod(is_hidden_matrix)
    hyperball_norms: dict | None = None

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        foreach: bool | None = None,
        maximize: bool = False,
        capturable: bool = False,
        differentiable: bool = False,
        fused: bool | None = None,
        decoupled_weight_decay: bool = False,
        hyperball_eps: float = 1e-10,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=adam_eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            foreach=foreach,
            maximize=maximize,
            capturable=capturable,
            differentiable=differentiable,
            fused=fused,
            decoupled_weight_decay=decoupled_weight_decay,
        )
        for group in [self.defaults, *self.param_groups]:
            group.setdefault("adam_eps", group.pop("eps"))
            group.setdefault("hyperball_eps", hyperball_eps)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        if _is_hidden_matrix_group(param_group):
            param_group.update(weight_decay=0.0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            adam_eps = group["adam_eps"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.layout != torch.strided:
                    raise RuntimeError("AdamH does not support sparse gradients")
                # Keep moments and projection arithmetic at least float32.
                dtype = torch.promote_types(param.dtype, torch.float32)
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param, dtype=dtype)
                    state["exp_avg_sq"] = torch.zeros_like(param, dtype=dtype)
                    state["radius"] = torch.linalg.vector_norm(
                        param, dim=(-2, -1), keepdim=True, dtype=dtype
                    )
                state["step"] += 1
                grad = param.grad.to(dtype=dtype)
                exp_avg = state["exp_avg"].lerp_(grad, 1 - beta1)
                exp_avg_sq = state["exp_avg_sq"].mul_(beta2)
                exp_avg_sq.addcmul_(grad, grad, value=1 - beta2)
                if lr == 0.0:
                    continue
                step = state["step"]
                denom = exp_avg_sq.sqrt().div_(math.sqrt(1 - beta2**step))
                denom.add_(adam_eps)
                direction = exp_avg.div(denom).div_(1 - beta1**step)
                _hyperball_step(
                    param,
                    direction,
                    state["radius"],
                    lr,
                    group["hyperball_eps"],
                    self.hyperball_norms,
                )
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Restore the saved step counter and unrounded state tensors.
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for param, saved_id in zip(group["params"], saved_group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                if "step" in saved_state:
                    self.state[param]["step"] = int(saved_state["step"])
                dtype = torch.promote_types(param.dtype, torch.float32)
                if dtype == param.dtype:
                    continue
                for key in ("exp_avg", "exp_avg_sq", "radius"):
                    if key in saved_state:
                        self.state[param][key] = saved_state[key].to(
                            device=param.device, dtype=dtype, copy=True
                        )


class LionOptimizer(torch.optim.Optimizer):
    """Lion sign-momentum optimizer. https://arxiv.org/abs/2302.06675"""

    family = "lion"

    def __init__(
        self,
        params,
        lr: float,
        betas=(0.9, 0.99),
        weight_decay: float = 0.0,
        foreach: bool = True,
    ):
        if lr <= 0.0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        defaults = dict(
            lr=lr, betas=tuple(betas), weight_decay=weight_decay, foreach=foreach
        )
        super().__init__(params, defaults)

    @staticmethod
    def _single_tensor_lion(params, grads, exp_avgs, lr, beta1, beta2, wd):
        for p, g, m in zip(params, grads, exp_avgs):
            update = m.mul(beta1).add_(g, alpha=1 - beta1).sign_()
            p.mul_(1 - lr * wd).add_(update, alpha=-lr)
            m.mul_(beta2).add_(g, alpha=1 - beta2)

    @staticmethod
    def _multi_tensor_lion(params, grads, exp_avgs, lr, beta1, beta2, wd):
        # foreach kernels require uniform device + dtype per call; group accordingly.
        grouped: dict = {}
        for p, g, m in zip(params, grads, exp_avgs):
            key = (p.device, p.dtype)
            if key not in grouped:
                grouped[key] = ([], [], [])
            grouped[key][0].append(p)
            grouped[key][1].append(g)
            grouped[key][2].append(m)

        for p_list, g_list, m_list in grouped.values():
            update = torch._foreach_mul(m_list, beta1)
            torch._foreach_add_(update, g_list, alpha=1 - beta1)
            torch._foreach_sign_(update)

            torch._foreach_mul_(p_list, 1 - lr * wd)
            torch._foreach_add_(p_list, update, alpha=-lr)

            torch._foreach_mul_(m_list, beta2)
            torch._foreach_add_(m_list, g_list, alpha=1 - beta2)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            wd = group["weight_decay"]
            foreach = group.get("foreach", True)

            params, grads, exp_avgs = [], [], []
            for p in group["params"]:
                if p.grad is None:
                    continue
                params.append(p)
                grads.append(p.grad)
                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                exp_avgs.append(state["exp_avg"])

            if not params:
                continue

            fn = self._multi_tensor_lion if foreach else self._single_tensor_lion
            fn(params, grads, exp_avgs, lr=lr, beta1=beta1, beta2=beta2, wd=wd)

        return loss


def adjust_muon_lr(lr: float, adjust_lr_fn: str, dim_out: int, dim_in: int) -> float:
    """Scale Muon's learning rate by matrix shape."""
    if adjust_lr_fn == "original":
        return lr * math.sqrt(max(1, dim_out / dim_in))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * (0.2 * math.sqrt(max(dim_out, dim_in)))
    raise ValueError(f"unknown adjust_lr_fn: {adjust_lr_fn!r}")


HeadLayout = tuple[tuple[int, bool], ...]  # (rows per head, optimize per head)


def split_heads(tensor: torch.Tensor, layout: HeadLayout | None):
    """Return writable views of the projections packed into each head."""
    if layout is None:
        return (tensor,)
    widths = [width for width, _ in layout]
    heads = tensor.unflatten(-2, (-1, sum(widths)))
    return heads.split(widths, dim=-2)


def broadcast_adam_mini_rows(values: torch.Tensor, layout: HeadLayout):
    """Broadcast compact head statistics to projection rows, including packed MLA K/V."""
    widths = [1 if per_head else width for width, per_head in layout]
    parts = values.split(widths, dim=1)
    rows = [part.expand(-1, width) for part, (width, _) in zip(parts, layout)]
    return torch.cat(rows, dim=1).reshape(-1, 1)


class AdamWMiniOptimizer(AdamWOptimizer):
    """Adam-mini (arXiv:2406.16793) shares second moments except for biases."""

    family = "adam-mini"

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        adam_eps: float = 1e-8,
        weight_decay: float = 1e-2,
        fused: bool = False,
    ):
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            adam_eps=adam_eps,
            weight_decay=weight_decay,
            fused=fused,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            names = group.get("param_names")
            for index, param in enumerate(group["params"]):
                if param.grad is None:
                    continue
                if param.grad.layout != torch.strided:
                    raise RuntimeError("Adam-mini does not support sparse gradients")
                dtype = torch.promote_types(param.dtype, torch.float32)
                grad = param.grad.to(dtype=dtype)
                name = names[index].lower() if names else ""
                layout = None
                if _is_matrix(name, param):
                    layout = group.get("head_layout")
                    # Reduce before squaring to avoid a full-size temporary.
                    squares = torch.linalg.vector_norm(grad, dim=-1, keepdim=True)
                    squares.square_().div_(grad.size(-1))
                elif "bias" in name:
                    squares = grad.square()
                else:
                    squares = grad.square().mean()
                if layout:
                    parts = split_heads(squares, layout)
                    squares = torch.cat(
                        [
                            part.mean(dim=1, keepdim=True) if per_head else part
                            for part, (_, per_head) in zip(parts, layout)
                        ],
                        dim=1,
                    ).squeeze(-1)

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(squares)
                state["step"] += 1
                step = state["step"]
                momentum = state["exp_avg"].lerp_(grad, 1 - beta1)
                variance = state["exp_avg_sq"].lerp_(squares, 1 - beta2)
                if lr == 0.0:
                    continue
                denom = variance.sqrt().div_(math.sqrt(1 - beta2**step))
                denom.add_(group["adam_eps"])
                if layout:
                    denom = broadcast_adam_mini_rows(denom, layout)
                param.mul_(1 - lr * group["weight_decay"])
                param.addcdiv_(momentum, denom, value=-lr / (1 - beta1**step))
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Restore the saved step counter and unrounded state tensors.
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for param, saved_id in zip(group["params"], saved_group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                if not saved_state:
                    continue
                state = self.state[param]
                state["step"] = int(saved_state["step"])
                dtype = torch.promote_types(param.dtype, torch.float32)
                if dtype != param.dtype:
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = saved_state[key].to(
                            device=param.device, dtype=dtype, copy=True
                        )


class AdamCMiniOptimizer(AdamCOptimizer, AdamWMiniOptimizer):
    """Apply AdamC's decay correction around the Adam-mini update."""

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        param_group.setdefault("use_corrected_weight_decay", True)
        param_group.setdefault("max_lr", param_group["lr"])


def muon_blocks(tensor: torch.Tensor, layout: HeadLayout | None):
    """Pair each view with the matrix dimensions used by Newton-Schulz."""
    for index, block in enumerate(split_heads(tensor, layout)):
        rows, cols = block.shape[-2:]
        if layout and not layout[index][1]:
            rows *= block.size(-3)
        yield block, rows, cols


def muon_matrix_norms(tensor: torch.Tensor, layout: HeadLayout | None):
    if layout is None:
        return tensor.norm(dim=(-2, -1), keepdim=True)
    norms = [
        block.reshape(-1, rows, cols).norm(dim=(-2, -1), keepdim=True)
        for block, rows, cols in muon_blocks(tensor, layout)
    ]
    return norms[0] if len(norms) == 1 else torch.cat(norms)


def _newton_schulz(X, ns_coefficients, ns_steps, muon_eps):
    """Run quintic Newton-Schulz on [batch, rows, cols] matrices."""
    a, b, c = ns_coefficients
    # Spectral norm <= 1 via per-matrix Frobenius norm.
    X = X / X.norm(dim=(-2, -1), keepdim=True).clamp_min(muon_eps)
    for _ in range(ns_steps):
        gram = X @ X.mT
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        X = torch.baddbmm(X, gram_update, X, beta=a)
    return X


def _orthogonalize_updates(updates, group):
    """Batch parameters, heads and experts, then restore each block's shape."""
    stacked = torch.stack(updates)
    directions = []
    for block, rows, cols in muon_blocks(stacked, group.get("head_layout")):
        matrices = block.bfloat16().reshape(-1, rows, cols)
        if rows > cols:  # work on the smaller Gram side
            matrices = matrices.mT
        max_batch = max(1, group["ns_max_batch_elems"] // (rows * cols))
        chunks = [
            _newton_schulz(
                chunk, group["ns_coefficients"], group["ns_steps"], group["muon_eps"]
            )
            for chunk in matrices.split(max_batch)
        ]
        ortho = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
        if rows > cols:
            ortho = ortho.mT
        directions.append((ortho.reshape_as(block), rows, cols))
    return directions


class MuonOptimizer(torch.optim.Optimizer):
    """Muon for 2D and batched MoE matrices. https://kellerjordan.github.io/posts/muon/"""

    family = "muon"
    selects_matrix = staticmethod(is_hidden_matrix)

    def __init__(
        self,
        params,
        lr: float,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_max_batch_elems: int = 8_000_000,
        muon_eps: float = 1e-8,
        ns_steps: int = 5,
        adjust_lr_fn: str = "original",
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=tuple(ns_coefficients),
            ns_max_batch_elems=ns_max_batch_elems,
            muon_eps=muon_eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(
                        f"Muon needs matrix params (ndim>=2), got shape {tuple(p.size())}"
                    )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]

            buckets: dict = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                buckets.setdefault((tuple(p.shape), p.dtype, p.device), []).append(p)

            for params in buckets.values():
                grads = [p.grad for p in params]
                bufs = []
                for p in params:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    bufs.append(state["momentum_buffer"])

                torch._foreach_lerp_(bufs, grads, 1 - momentum)
                updates = (
                    torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs
                )

                layout = group.get("head_layout")
                directions = _orthogonalize_updates(updates, group)
                for index, (ortho, rows, cols) in enumerate(directions):
                    targets = (
                        [split_heads(p, layout)[index] for p in params]
                        if layout
                        else params
                    )
                    adjusted_lr = adjust_muon_lr(lr, group["adjust_lr_fn"], rows, cols)
                    torch._foreach_mul_(targets, 1 - lr * wd)
                    torch._foreach_add_(
                        targets, list(ortho.unbind(0)), alpha=-adjusted_lr
                    )
        return loss


class MuonSOptimizer(MuonOptimizer):
    """Apply Muon to all weight matrices, including embeddings, heads, and routers."""

    selects_matrix = staticmethod(_is_matrix)


class MuonCOptimizer(MuonOptimizer):
    """Muon with corrected weight decay. https://arxiv.org/abs/2506.02285"""

    def __init__(
        self,
        params,
        lr: float,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_max_batch_elems: int = 8_000_000,
        muon_eps: float = 1e-8,
        ns_steps: int = 5,
        adjust_lr_fn: str = "original",
    ):
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            ns_max_batch_elems=ns_max_batch_elems,
            muon_eps=muon_eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        for group in self.param_groups:
            group.setdefault("use_corrected_weight_decay", True)
            group.setdefault("max_lr", group["lr"])

    @torch.no_grad()
    def step(self, closure=None):
        original_weight_decays = []
        try:
            for group in self.param_groups:
                if not group.get("use_corrected_weight_decay", False):
                    continue
                if group["lr"] == 0.0:
                    continue
                original_weight_decays.append((group, group["weight_decay"]))
                group["weight_decay"] *= group["lr"] / group["max_lr"]
            return super().step(closure)
        finally:
            for group, weight_decay in original_weight_decays:
                group["weight_decay"] = weight_decay


class MuonHOptimizer(MuonOptimizer):
    """Muon on fixed Frobenius spheres. https://arxiv.org/abs/2606.16899"""

    family = "muonh"
    hyperball_norms: dict | None = None

    def __init__(
        self,
        params,
        lr: float,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients=(3.4445, -4.7750, 2.0315),
        ns_max_batch_elems: int = 8_000_000,
        muon_eps: float = 1e-8,
        ns_steps: int = 5,
        adjust_lr_fn: str = "original",
        hyperball_eps: float = 1e-10,
    ):
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            ns_max_batch_elems=ns_max_batch_elems,
            muon_eps=muon_eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        for group in [self.defaults, *self.param_groups]:
            group.setdefault("hyperball_eps", hyperball_eps)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        if _is_hidden_matrix_group(param_group):
            param_group["weight_decay"] = 0.0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            layout = group.get("head_layout")
            momentum = group["momentum"]
            nesterov = group["nesterov"]

            buckets: dict = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                buckets.setdefault((tuple(p.shape), p.dtype, p.device), []).append(p)

            for params in buckets.values():
                grads = [p.grad for p in params]
                momentum_buffers = []
                for p in params:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p.grad)
                    if "radius" not in state:
                        state["radius"] = muon_matrix_norms(p.float(), layout)
                    momentum_buffers.append(state["momentum_buffer"])

                torch._foreach_lerp_(momentum_buffers, grads, 1 - momentum)
                updates = (
                    torch._foreach_lerp(grads, momentum_buffers, momentum)
                    if nesterov
                    else momentum_buffers
                )

                if lr == 0.0:
                    continue

                directions = _orthogonalize_updates(updates, group)
                for index, p in enumerate(params):
                    radius = self.state[p]["radius"]
                    norms = self.hyperball_norms
                    if layout and norms is not None:
                        norms = {}
                    offset = 0
                    for block, target in enumerate(split_heads(p, layout)):
                        per_head = layout is None or layout[block][1]
                        block_radius = radius
                        if layout and len(layout) > 1:
                            count = target.size(0) if per_head else 1
                            block_radius = radius.narrow(0, offset, count)
                            offset += count
                        ortho, _, _ = directions[block]
                        _hyperball_step(
                            target,
                            ortho[index],
                            block_radius,
                            lr,
                            group["hyperball_eps"],
                            norms,
                            (-2, -1) if per_head else (-3, -2, -1),
                        )
                    if layout and norms is not None:
                        self.hyperball_norms[p] = tuple(
                            torch.cat(pair) for pair in zip(*norms.values())
                        )
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # The base loader casts floating state to the parameter dtype.
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for param, saved_id in zip(group["params"], saved_group["params"]):
                saved_state = state_dict["state"].get(saved_id, {})
                if "radius" in saved_state:
                    self.state[param]["radius"] = saved_state["radius"].to(
                        device=param.device, dtype=torch.float32, copy=True
                    )


FALLBACK_OPTIMIZER_REGISTRY = {
    "adamw": AdamWOptimizer,
    "adamw-mini": AdamWMiniOptimizer,
    "lion": LionOptimizer,
}

MATRIX_OPTIMIZER_REGISTRY = {
    "adamw": AdamWOptimizer,
    "adamc": AdamCOptimizer,
    "adamw-mini": AdamWMiniOptimizer,
    "adamc-mini": AdamCMiniOptimizer,
    "adamh": AdamHOptimizer,
    "lion": LionOptimizer,
    "muonw": MuonOptimizer,
    "muonc": MuonCOptimizer,
    "muons": MuonSOptimizer,
    "muonh": MuonHOptimizer,
}


class CompositeOptimizer:
    """Run separate optimizers for matrix and fallback parameter partitions."""

    def __init__(
        self,
        matrix_groups,
        fallback_groups,
        lr: float,
        matrix_cls: str = "adamw",
        matrix_kwargs: dict | None = None,
        fallback_cls: str = "adamw",
        fallback_kwargs: dict | None = None,
    ):
        self.matrix_optimizer_cls = MATRIX_OPTIMIZER_REGISTRY.get(matrix_cls)
        if self.matrix_optimizer_cls is None:
            raise ValueError(f"unknown matrix optimizer: {matrix_cls!r}")
        self.fallback_optimizer_cls = FALLBACK_OPTIMIZER_REGISTRY.get(fallback_cls)
        if self.fallback_optimizer_cls is None:
            raise ValueError(f"unknown fallback optimizer: {fallback_cls!r}")
        matrix_groups = list(matrix_groups)
        fallback_groups = list(fallback_groups)
        if matrix_groups or fallback_groups:
            matrix_groups = matrix_groups or [{"params": [], "max_lr": lr}]
            fallback_groups = fallback_groups or [{"params": [], "max_lr": lr}]
        self.matrix_cls = matrix_cls
        matrix_kwargs = {} if matrix_kwargs is None else matrix_kwargs
        self.matrix = self.matrix_optimizer_cls(matrix_groups, lr=lr, **matrix_kwargs)
        self.fallback_cls = fallback_cls
        fallback_kwargs = {} if fallback_kwargs is None else fallback_kwargs
        self.fallback = self.fallback_optimizer_cls(
            fallback_groups, lr=lr, **fallback_kwargs
        )
        self._optimizers = [self.matrix, self.fallback]

        selects_matrix = getattr(
            self.matrix_optimizer_cls, "selects_matrix", is_hidden_matrix
        )
        matrix_params = set()
        for group in self.matrix.param_groups:
            names = group.get("param_names")
            for index, param in enumerate(group["params"]):
                name = names[index] if names is not None else ""
                if not selects_matrix(name, param):
                    raise ValueError(f"ineligible parameter for {matrix_cls}: {name!r}")
                matrix_params.add(param)
        if any(
            param in matrix_params
            for group in self.fallback.param_groups
            for param in group["params"]
        ):
            raise ValueError("a parameter cannot belong to both optimizer roles")

    @property
    def param_groups(self):
        return self.matrix.param_groups + self.fallback.param_groups

    @property
    def state(self):
        merged = {}
        for opt in self._optimizers:
            merged.update(opt.state)
        return merged

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self._optimizers:
            opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        for opt in self._optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {
            "matrix": self.matrix.state_dict(),
            "matrix_cls": self.matrix_cls,
            "fallback": self.fallback.state_dict(),
            "fallback_cls": self.fallback_cls,
        }

    def load_state_dict(self, state_dict):
        saved_matrix_cls = state_dict["matrix_cls"]
        if saved_matrix_cls != self.matrix_cls:
            raise ValueError(
                f"checkpoint matrix optimizer {saved_matrix_cls!r} does not match "
                f"configured optimizer {self.matrix_cls!r}"
            )
        saved_fallback_cls = state_dict["fallback_cls"]
        if saved_fallback_cls != self.fallback_cls:
            raise ValueError(
                f"checkpoint fallback optimizer {saved_fallback_cls!r} does not match "
                f"configured optimizer {self.fallback_cls!r}"
            )
        for role, optimizer in zip(("matrix", "fallback"), self._optimizers):
            saved_groups = state_dict[role]["param_groups"]
            groups = optimizer.param_groups
            if len(saved_groups) != len(groups):
                raise ValueError(f"checkpoint {role} parameter groups do not match")
            for saved, current in zip(saved_groups, groups):
                if saved.get("head_layout") != current.get("head_layout"):
                    raise ValueError(f"checkpoint {role} head layout does not match")
                if len(saved["params"]) != len(current["params"]) or (
                    "param_names" in saved
                    and "param_names" in current
                    and saved["param_names"] != current["param_names"]
                ):
                    raise ValueError(
                        f"checkpoint {role} parameter assignment does not match"
                    )
        self.matrix.load_state_dict(state_dict["matrix"])
        self.fallback.load_state_dict(state_dict["fallback"])


def build_optimizer(
    model: torch.nn.Module, config: "TrainConfig"
) -> CompositeOptimizer:
    """Build optimizer groups with decay and per-parameter learning-rate multipliers.

    The first matching `lr_mult` regex sets each parameter's multiplier.
    """
    kwargs = config.optimizer.optimizer_kwargs
    matrix = kwargs["matrix"]
    fallback = kwargs["fallback"]
    matrix_name = matrix["optimizer_cls"]
    fallback_name = fallback["optimizer_cls"]
    matrix_cls = MATRIX_OPTIMIZER_REGISTRY[matrix_name]
    correct_matrix_decay = issubclass(matrix_cls, (AdamCOptimizer, MuonCOptimizer))
    selects_matrix = getattr(matrix_cls, "selects_matrix", is_hidden_matrix)
    patterns = [(re.compile(k), k) for k in config.optimizer.lr_mult.keys()]
    matrix_kwargs = matrix["optimizer_kwargs"].copy()
    head_layouts = {}
    qk_per_head = matrix_kwargs.pop("qk_per_head", True)
    v_per_head = matrix_kwargs.pop("v_per_head", False)
    if issubclass(matrix_cls, (MuonOptimizer, AdamWMiniOptimizer)) and (
        qk_per_head or v_per_head
    ):
        per_head = {"q": qk_per_head, "k": qk_per_head, "v": v_per_head}
        for module in model.modules():
            if not hasattr(module, "head_layouts"):
                continue
            for param, widths in module.head_layouts().items():
                layout = tuple(
                    (width, per_head[role]) for role, width in widths.items() if width
                )
                if any(enabled for _, enabled in layout):
                    head_layouts[param] = layout
    groups: dict = {}

    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        matched = None
        for rx, key in patterns:
            if rx.search(param_name):
                matched = key
                break
        is_no_decay = not _is_matrix(param_name, param)
        use_matrix_optimizer = selects_matrix(param_name, param)
        use_corrected_weight_decay = use_matrix_optimizer and correct_matrix_decay
        group_params = groups.setdefault(
            (
                matched,
                is_no_decay,
                use_corrected_weight_decay,
                use_matrix_optimizer,
                head_layouts.get(param),
            ),
            [],
        )
        group_params.append((param_name, param))

    matrix_groups = []
    fallback_groups = []
    for (
        matched,
        is_no_decay,
        use_corrected_weight_decay,
        use_matrix_optimizer,
        head_layout,
    ), params in groups.items():
        mult = config.optimizer.lr_mult.get(matched, 1.0)
        peak_lr = config.optimizer.lr * mult
        group = {
            "params": params,
            "lr": peak_lr,
            "max_lr": peak_lr,
            "use_corrected_weight_decay": use_corrected_weight_decay,
        }
        if is_no_decay:
            group["weight_decay"] = 0.0
        if head_layout is not None:
            group["head_layout"] = head_layout
        if use_matrix_optimizer:
            matrix_groups.append(group)
        else:
            fallback_groups.append(group)

    return CompositeOptimizer(
        matrix_groups,
        fallback_groups,
        lr=config.optimizer.lr,
        matrix_cls=matrix_name,
        matrix_kwargs=matrix_kwargs,
        fallback_cls=fallback_name,
        fallback_kwargs=fallback["optimizer_kwargs"],
    )


class DecayScheduler:
    """Linear warmup followed by decay to min_lr at max_steps."""

    def __init__(
        self, optimizer, warmup_steps: int, max_steps: int, min_lr: float, max_lr: float
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.current_step = 0

    def step(self):
        self.current_step += 1
        fraction = self.get_lr() / self.max_lr
        for group in self.optimizer.param_groups:
            group["lr"] = group["max_lr"] * fraction

    def get_lr(self):
        if self.current_step >= self.max_steps:
            return self.min_lr
        if self.current_step < self.warmup_steps:
            return self.max_lr * self.current_step / self.warmup_steps
        progress = (self.current_step - self.warmup_steps) / (
            self.max_steps - self.warmup_steps
        )
        fraction = self._decay_fraction(progress)
        return self.min_lr + (self.max_lr - self.min_lr) * fraction

    def _decay_fraction(self, progress):
        raise NotImplementedError

    def state_dict(self):
        return {
            "current_step": self.current_step,
            "warmup_steps": self.warmup_steps,
            "max_steps": self.max_steps,
            "min_lr": self.min_lr,
            "max_lr": self.max_lr,
        }

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
        self.warmup_steps = state_dict.get("warmup_steps", self.warmup_steps)
        self.max_steps = state_dict.get("max_steps", self.max_steps)
        self.min_lr = state_dict.get("min_lr", self.min_lr)
        self.max_lr = state_dict.get("max_lr", self.max_lr)


class CosineDecayScheduler(DecayScheduler):
    """Linear warmup followed by cosine decay to min_lr."""

    def _decay_fraction(self, progress):
        return 0.5 * (1 + math.cos(math.pi * progress))


class ConstantDecayScheduler(DecayScheduler):
    """Linear warmup followed by a fixed LR decrement per step to min_lr."""

    def _decay_fraction(self, progress):
        return 1 - progress


class ConstantLRScheduler:
    """Linear warmup from 0 to max_lr over `warmup_steps`, then constant at max_lr."""

    def __init__(self, optimizer, warmup_steps: int, max_lr: float):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_lr = max_lr
        self.current_step = 0

    def step(self):
        self.current_step += 1
        fraction = self.get_lr() / self.max_lr
        for group in self.optimizer.param_groups:
            group["lr"] = group["max_lr"] * fraction

    def get_lr(self):
        if self.warmup_steps > 0 and self.current_step < self.warmup_steps:
            return self.max_lr * self.current_step / self.warmup_steps
        return self.max_lr

    def state_dict(self):
        return {
            "current_step": self.current_step,
            "warmup_steps": self.warmup_steps,
            "max_lr": self.max_lr,
        }

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
        self.warmup_steps = state_dict.get("warmup_steps", self.warmup_steps)
        self.max_lr = state_dict.get("max_lr", self.max_lr)


SCHEDULER_REGISTRY = {
    "cosine_decay": CosineDecayScheduler,
    "constant": ConstantLRScheduler,
    "constant_decay": ConstantDecayScheduler,
}


def build_scheduler(optimizer, config: "TrainConfig"):
    """Build the configured learning-rate scheduler."""
    name = config.optimizer.lr_scheduler_cls
    scheduler_cls = SCHEDULER_REGISTRY.get(name)
    if scheduler_cls is None:
        raise ValueError(
            f"unknown scheduler: {name!r}; expected one of {sorted(SCHEDULER_REGISTRY)}"
        )
    kwargs = config.optimizer.lr_scheduler_kwargs
    if issubclass(scheduler_cls, DecayScheduler):
        kwargs = dict(max_steps=config.training.max_steps, **kwargs)
    return scheduler_cls(optimizer, max_lr=config.optimizer.lr, **kwargs)
