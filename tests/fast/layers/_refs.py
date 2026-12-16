"""
Eager reference implementations for layer-level numerical parity tests.
"""

import math

import torch
import torch.nn as nn


# Per-dtype atol. SIMPLE = elementwise/reduction, COMPOUND = GEMM+softmax stacks.
# 1 ULP at output magnitude |x| = 2^(-mantissa_bits) × |x|; here we use |x|~1.
# fp16/bf16 follow ULP multipliers (5× SIMPLE, 10× COMPOUND);
# fp32 uses the conventional 1e-5 noise floor (kernel drift dominates over ULP).
#   fp32 (23-bit mantissa, 1 ULP ≈ 1e-7):  SIMPLE 1e-5 (80×),  COMPOUND 1e-5 (80×)
#   fp16 (10-bit mantissa, 1 ULP ≈ 1e-3):  SIMPLE 5e-3  (5×),  COMPOUND 1e-2 (10×)
#   bf16 ( 7-bit mantissa, 1 ULP ≈ 8e-3):  SIMPLE 4e-2  (5×),  COMPOUND 8e-2 (10×)
SIMPLE_DTYPES = [
    (torch.float32, 1e-5),
    (torch.float16, 5e-3),
    (torch.bfloat16, 4e-2),
]
COMPOUND_DTYPES = [
    (torch.float32, 1e-5),
    (torch.float16, 1e-2),
    (torch.bfloat16, 8e-2),
]


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """y = weight * x / sqrt(mean(x^2) + eps), reduction in fp32."""
    dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * out.to(dtype)


def layernorm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """y = weight * (x - mean) / sqrt(var + eps) + bias, reduction in fp32."""
    dtype = x.dtype
    xf = x.float()
    mean = xf.mean(-1, keepdim=True)
    var = xf.var(-1, keepdim=True, unbiased=False)
    out = (xf - mean) * torch.rsqrt(var + eps)
    out = weight * out.to(dtype)
    if bias is not None:
        out = out + bias
    return out


# ---------------------------- Activations ----------------------------

# --- Ungated (unary): x → act(x) ---


def relu_ref(x: torch.Tensor) -> torch.Tensor:
    """relu(x) = max(x, 0)."""
    return torch.where(x > 0, x, torch.zeros_like(x))


def gelu_ref(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))). Matches F.gelu(approximate='none')."""
    xf = x.float()
    return (0.5 * xf * (1.0 + torch.erf(xf / math.sqrt(2.0)))).to(x.dtype)


def silu_ref(x: torch.Tensor) -> torch.Tensor:
    """silu(x) = x * sigmoid(x)."""
    xf = x.float()
    return (xf * torch.sigmoid(xf)).to(x.dtype)


def situ_ref(x: torch.Tensor, beta: float = 4.0) -> torch.Tensor:
    xf = x.float()
    return ((xf / beta).tanh() * xf.sigmoid() * beta).to(x.dtype)


def leaky_relu_ref(x: torch.Tensor) -> torch.Tensor:
    """leaky_relu(x, 0.01) = x if x > 0 else 0.01 * x."""
    xf = x.float()
    return torch.where(xf > 0, xf, 0.01 * xf).to(x.dtype)


def relu2_ref(x: torch.Tensor) -> torch.Tensor:
    return (relu_ref(x.float()) ** 2).to(x.dtype)


def gelu2_ref(x: torch.Tensor) -> torch.Tensor:
    return (gelu_ref(x.float()) ** 2).to(x.dtype)


def silu2_ref(x: torch.Tensor) -> torch.Tensor:
    return (silu_ref(x.float()) ** 2).to(x.dtype)


def situ2_ref(x: torch.Tensor, beta: float = 4.0) -> torch.Tensor:
    return (situ_ref(x.float(), beta=beta) ** 2).to(x.dtype)


def leaky_relu2_ref(x: torch.Tensor) -> torch.Tensor:
    return (leaky_relu_ref(x.float()) ** 2).to(x.dtype)


# --- Gated (GLU family): (gate, up) → act(gate) * up ---


def reglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (relu_ref(gate.float()) * up.float()).to(gate.dtype)


def geglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (gelu_ref(gate.float()) * up.float()).to(gate.dtype)


def swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (silu_ref(gate.float()) * up.float()).to(gate.dtype)


def situglu_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_beta: float = 4.0,
    up_beta: float = 25.0,
) -> torch.Tensor:
    """SiTU-GLU from Kimi K3, arXiv:2607.24653, Eq. 12."""
    gate_float = gate.float()
    gate_response = (gate_float / gate_beta).tanh() * gate_float.sigmoid()
    up_response = (up.float() / up_beta).tanh()
    return (gate_response * up_response * (gate_beta * up_beta)).to(gate.dtype)


def leaky_reglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (leaky_relu_ref(gate.float()) * up.float()).to(gate.dtype)


def reglu2_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ((relu_ref(gate.float()) ** 2) * up.float()).to(gate.dtype)


def geglu2_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ((gelu_ref(gate.float()) ** 2) * up.float()).to(gate.dtype)


def swiglu2_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ((silu_ref(gate.float()) ** 2) * up.float()).to(gate.dtype)


def situglu2_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_beta: float = 4.0,
    up_beta: float = 25.0,
) -> torch.Tensor:
    gate_response = situ2_ref(gate.float(), beta=gate_beta)
    up_response = up_beta * (up.float() / up_beta).tanh()
    return (gate_response * up_response).to(gate.dtype)


def leaky_reglu2_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return ((leaky_relu_ref(gate.float()) ** 2) * up.float()).to(gate.dtype)


def bilinear_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Bilinear GLU: gate * up (no unary activation_cls). From Shazeer 2020."""
    return (gate.float() * up.float()).to(gate.dtype)


def bilinear2_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Squared Bilinear GLU: gate² * up (squared identity activation_cls on gate)."""
    return ((gate.float() ** 2) * up.float()).to(gate.dtype)


def powlu_ref(x: torch.Tensor) -> torch.Tensor:
    """PowLU helper (unary part of the gated activation_cls). arXiv:2605.25704, m=3.
    Pos branch: x · x^(m/(sqrt(x)+1)) · sigmoid(x).
    Neg branch: x² · sigmoid(x)  (equals x · silu(x))."""
    m = 3.0
    safe_x = torch.where(x > 0, x, torch.ones_like(x))
    exponent = m / (torch.sqrt(safe_x) + 1.0)
    pos = x * (safe_x**exponent) * torch.sigmoid(x)
    neg = x * x * torch.sigmoid(x)
    return torch.where(x > 0, pos, neg)


def powlu_gated_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """PowLU GLU: powlu(gate) * up. The gated form from arXiv:2605.25704."""
    return (powlu_ref(gate.float()) * up.float()).to(gate.dtype)


REFS = {
    "relu": relu_ref,
    "gelu": gelu_ref,
    "silu": silu_ref,
    "situ": situ_ref,
    "leaky_relu": leaky_relu_ref,
    "relu2": relu2_ref,
    "gelu2": gelu2_ref,
    "silu2": silu2_ref,
    "situ2": situ2_ref,
    "leaky_relu2": leaky_relu2_ref,
    "reglu": reglu_ref,
    "geglu": geglu_ref,
    "swiglu": swiglu_ref,
    "situglu": situglu_ref,
    "leaky_reglu": leaky_reglu_ref,
    "reglu2": reglu2_ref,
    "geglu2": geglu2_ref,
    "swiglu2": swiglu2_ref,
    "situglu2": situglu2_ref,
    "leaky_reglu2": leaky_reglu2_ref,
    "bilinear": bilinear_ref,
    "bilinear2": bilinear2_ref,
    "powlu": powlu_gated_ref,
}
GATED_ACTIVATIONS_REFS = {
    "relu": reglu_ref,
    "gelu": geglu_ref,
    "silu": swiglu_ref,
    "leaky_relu": leaky_reglu_ref,
    "relu2": reglu2_ref,
    "gelu2": geglu2_ref,
    "silu2": swiglu2_ref,
    "leaky_relu2": leaky_reglu2_ref,
    "bilinear": bilinear_ref,
    "bilinear2": bilinear2_ref,
    "powlu": powlu_gated_ref,
}


# ---------------------------- Position Embedding ----------------------------


def learned_pos_emb_ref(
    x: torch.Tensor, embedding_weight: torch.Tensor
) -> torch.Tensor:
    """Eager absolute positional embedding: x + W[:S] (broadcast over batch).

    x: (B, S, D); embedding_weight: (max_seq_len, D).
    """
    S = x.shape[1]
    return x + embedding_weight[:S]


def rope_cos_sin_ref(
    d_head: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager RoPE cos/sin tables.

    inv_freq[k] = 1 / theta^(2k / d_head) for k in [0, d_head/2).
    angles[p, k] = p * inv_freq[k]; concatenated along the last dim so
    rotate_half pairs the right components.
    Returns (cos, sin), each shape (max_seq_len, d_head), fp32.
    """
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles), torch.sin(angles)


def rope_ref(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Eager rotary position embedding: x * cos + rotate_half(x) * sin.

    rotate_half(x): split x last-dim into halves, return concat([-x2, x1]).
    x: (..., d_head); cos/sin: broadcastable to x's shape, in input dtype.
    """
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


# ---------------------------- Attention ----------------------------


def sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eager scaled-dot-product attention, matching streaming SDPA's precision pattern.

    Q@Kᵀ runs in fp32 (q,k upcast) so the logits matrix isn't quantized to input dtype
    before softmax — this is what flash / mem-efficient / cuDNN attention do internally.
    Softmax runs in fp32; attn is cast back to input dtype before the second GEMM with v.
    Inputs (..., S, D); attn_mask is additive (-inf for masked, 0 for allowed).
    """
    dtype = q.dtype
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    logits = (
        q.float() @ k.float().mT
    ) * scale  # fp32 GEMM, no input-dtype logit quantization
    if is_causal:
        Sq, Sk = q.shape[-2], k.shape[-2]
        causal = torch.ones(Sq, Sk, dtype=torch.bool, device=q.device).tril()
        logits = logits.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        logits = logits + attn_mask.float()
    if sinks is None:
        attn = logits.softmax(dim=-1).to(dtype)
    else:
        normalizer = torch.logaddexp(
            logits.logsumexp(dim=-1, keepdim=True), sinks.float().view(1, -1, 1, 1)
        )
        attn = (logits - normalizer).exp().to(dtype)
    return attn @ v


def mha_ref(
    x: torch.Tensor,
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    n_heads: int,
    q_norm: nn.Module | None = None,
    k_norm: nn.Module | None = None,
    rope: nn.Module | None = None,
    position_ids: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    gate_proj: nn.Linear | None = None,
) -> torch.Tensor:
    """Eager MHA: q/k/v projections → optional qk_norm → optional rope → sdpa_ref → o_proj."""
    B, S, _ = x.shape
    d_head = q_proj.out_features // n_heads
    q = q_proj(x).reshape(B, S, n_heads, d_head).transpose(1, 2)
    k = k_proj(x).reshape(B, S, n_heads, d_head).transpose(1, 2)
    v = v_proj(x).reshape(B, S, n_heads, d_head).transpose(1, 2)
    if q_norm is not None:
        q = q_norm(q)
        k = k_norm(k)
    if rope is not None:
        q = rope(q, position_ids=position_ids)
        k = rope(k, position_ids=position_ids)
    attn = sdpa_ref(
        q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None), sinks=sinks
    )
    values = attn.transpose(1, 2)
    if gate_proj is not None:
        gates = gate_proj(x).sigmoid().reshape(B, S, n_heads, -1)
        values = values * gates
    return o_proj(values.reshape(B, S, n_heads * d_head))


def gqa_ref(
    x: torch.Tensor,
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
    o_proj: nn.Linear,
    n_heads: int,
    n_kv_heads: int,
    q_norm: nn.Module | None = None,
    k_norm: nn.Module | None = None,
    rope: nn.Module | None = None,
    position_ids: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    gate_proj: nn.Linear | None = None,
) -> torch.Tensor:
    """Eager GQA: GQA-shaped projections → optional qk_norm → optional rope → KV expansion → sdpa_ref → o_proj."""
    B, S, _ = x.shape
    d_head = q_proj.out_features // n_heads
    n_groups = n_heads // n_kv_heads
    q = q_proj(x).reshape(B, S, n_heads, d_head).transpose(1, 2)
    k = k_proj(x).reshape(B, S, n_kv_heads, d_head).transpose(1, 2)
    v = v_proj(x).reshape(B, S, n_kv_heads, d_head).transpose(1, 2)
    if q_norm is not None:
        q = q_norm(q)
        k = k_norm(k)
    if rope is not None:
        q = rope(q, position_ids=position_ids)
        k = rope(k, position_ids=position_ids)
    k = k.repeat_interleave(n_groups, dim=1)
    v = v.repeat_interleave(n_groups, dim=1)
    attn = sdpa_ref(
        q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None), sinks=sinks
    )
    values = attn.transpose(1, 2)
    if gate_proj is not None:
        gates = gate_proj(x).sigmoid().reshape(B, S, n_heads, -1)
        values = values * gates
    return o_proj(values.reshape(B, S, n_heads * d_head))


def mla_ref(
    x: torch.Tensor,
    q_proj: nn.Linear | None,
    kv_a_proj: nn.Linear,
    kv_b_proj: nn.Linear,
    o_proj: nn.Linear,
    n_heads: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    kv_a_norm: nn.Module,
    q_a_proj: nn.Linear | None = None,
    q_a_norm: nn.Module | None = None,
    q_b_proj: nn.Linear | None = None,
    rope: nn.Module | None = None,
    position_ids: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    gate_proj: nn.Linear | None = None,
) -> torch.Tensor:
    """Eager MLA: latent Q/KV compression → decoupled rope → sdpa_ref → o_proj."""
    B, S, _ = x.shape
    if q_a_proj is not None:
        q = q_b_proj(q_a_norm(q_a_proj(x)))
    else:
        q = q_proj(x)
    q = q.view(B, S, n_heads, qk_nope_head_dim + qk_rope_head_dim).transpose(1, 2)
    q_nope, q_rope = q.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)

    compressed = kv_a_proj(x)
    c_kv, k_rope = compressed.split([kv_b_proj.in_features, qk_rope_head_dim], dim=-1)
    k_rope = k_rope.view(B, S, 1, qk_rope_head_dim).transpose(1, 2)
    kv = (
        kv_b_proj(kv_a_norm(c_kv))
        .view(B, S, n_heads, qk_nope_head_dim + v_head_dim)
        .transpose(1, 2)
    )
    k_nope, v = kv.split([qk_nope_head_dim, v_head_dim], dim=-1)

    if rope is not None:
        q_rope = rope(q_rope, position_ids=position_ids)
        k_rope = rope(k_rope, position_ids=position_ids)

    q = torch.cat([q_nope, q_rope], dim=-1)
    k = torch.cat([k_nope, k_rope.expand(B, n_heads, S, qk_rope_head_dim)], dim=-1)
    attn = sdpa_ref(
        q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None), sinks=sinks
    )
    values = attn.transpose(1, 2)
    if gate_proj is not None:
        gates = gate_proj(x).sigmoid().reshape(B, S, n_heads, -1)
        values = values * gates
    return o_proj(values.reshape(B, S, n_heads * v_head_dim))


# ---------------------------- Dense MLP ----------------------


def dense_mlp_ref(
    x: torch.Tensor,
    down_proj: nn.Linear,
    activation_cls: str,
    up_proj: nn.Linear,
    gate_proj: nn.Linear | None = None,
) -> torch.Tensor:
    """Eager feed-forward:
        ungated (gate_proj omitted): down_proj(act(up_proj(x)))
        gated   (gate_proj given):   down_proj(act(gate_proj(x), up_proj(x)))
    `activation_cls` is a key in REFS ("relu"/"gelu"/"swiglu"/...).
    """
    if gate_proj is not None:
        hidden = REFS[activation_cls](gate_proj(x), up_proj(x))
    else:
        hidden = REFS[activation_cls](up_proj(x))
    return down_proj(hidden)


# ---------------------------- MoE ----------------------------


def moe_router_ref(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    n_routed_experts_per_token: int,
    normalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager MoE router: softmax(x @ gate.T) → topk → optional sum-to-1 normalize.

    GEMM in fp32 to mirror MoERouter.forward — see there for rationale.
    Returns (top_indices, top_weights, router_probs).
    """
    dtype = x.dtype
    logits = x.float() @ gate_weight.float().T
    router_probs = logits.softmax(-1)
    top_weights, top_indices = torch.topk(
        router_probs, n_routed_experts_per_token, dim=-1
    )
    if normalize:
        top_weights = top_weights / (top_weights.sum(-1, keepdim=True) + 1e-9)
    return top_indices, top_weights.to(dtype), router_probs.to(dtype)


def sparse_moe_block_ref(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    expert_down: torch.Tensor,
    n_routed_experts_per_token: int,
    activation_cls: str = "swiglu",
    expert_up: torch.Tensor | None = None,
    expert_gate: torch.Tensor | None = None,
    normalize: bool = True,
    expert_up_bias: torch.Tensor | None = None,
    expert_gate_bias: torch.Tensor | None = None,
    expert_down_bias: torch.Tensor | None = None,
    latent_down_weight: torch.Tensor | None = None,
    latent_up_weight: torch.Tensor | None = None,
    aux_loss_coef: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager sparse MoE: naive per-(token, slot) expert dispatch.

    Mirrors MLP's gated/ungated split:
      - gated   (expert_gate given): hidden = act(gate, up)
      - ungated (expert_gate omitted): hidden = act(up)
    both looked up by name in REFS.
    Optional bias tensors are applied per-expert when provided.

    LatentMoE (latent_down_weight (ℓ,d) and latent_up_weight (d,ℓ) given): experts run
    in latent space ℓ. Routing still uses the original x at dim d; the per-token expert
    input is x @ W↓ᵀ, expert outputs are accumulated in ℓ, then projected back via W↑.
    Returns (output (B,S,D), aux_loss scalar) — Switch Transformer load-balancing loss.
    """
    B, S, D = x.shape
    T = B * S
    E = gate_weight.shape[0]
    x_flat = x.view(T, D)

    top_indices, top_weights, router_probs = moe_router_ref(
        x_flat, gate_weight, n_routed_experts_per_token, normalize=normalize
    )

    # Routed-expert input: latent (x @ W↓ᵀ) or original x.
    expert_in = (
        x_flat @ latent_down_weight.T if latent_down_weight is not None else x_flat
    )
    output = torch.zeros(
        T, expert_in.shape[-1], dtype=x_flat.dtype, device=x_flat.device
    )
    for t in range(T):
        for slot in range(n_routed_experts_per_token):
            e = top_indices[t, slot].item()
            w = top_weights[t, slot]
            up = expert_in[t] @ expert_up[e].T
            if expert_up_bias is not None:
                up = up + expert_up_bias[e]
            if expert_gate is not None:
                gate = expert_in[t] @ expert_gate[e].T
                if expert_gate_bias is not None:
                    gate = gate + expert_gate_bias[e]
                hidden = REFS[activation_cls](gate, up)
            else:
                hidden = REFS[activation_cls](up)
            out_t = hidden @ expert_down[e].T
            if expert_down_bias is not None:
                out_t = out_t + expert_down_bias[e]
            output[t] = output[t] + w * out_t

    if latent_up_weight is not None:
        output = output @ latent_up_weight.T  # ℓ → d

    expert_counts = torch.zeros(E, dtype=torch.long, device=x.device)
    ones = torch.ones_like(top_indices.flatten())
    expert_counts.scatter_add_(0, top_indices.flatten(), ones)
    f = expert_counts.to(x.dtype) / T
    P = router_probs.mean(0)
    aux_loss = aux_loss_coef * E * (f * P).sum()

    return output.view(B, S, D), aux_loss
