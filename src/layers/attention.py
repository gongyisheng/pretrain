import importlib
import inspect
import types
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention

from src.layers.norm import RMSNorm

if TYPE_CHECKING:
    from src.layers.pos_emb import RoPE


def _sdpa(q, k, v, attn_mask=None, is_causal=False, sm_scale=None):
    if sm_scale is None:
        sm_scale = 1.0 / (q.shape[-1] ** 0.5)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=sm_scale
    )


_flex_attn = torch.compile(flex_attention)
_flex_attention_patched = False


def _call_sdpa(q, k, v, attn_mask, sinks=None):
    """Accept a dense mask or None for causal attention."""
    if sinks is not None:
        raise ValueError("attn_sink is not supported by sdpa backend")
    is_causal = attn_mask is None
    return _sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal)


def _patch_flex_attention():
    """Install before compilation; only ATTN_SINK_FP32_OUTPUT calls change behavior."""
    global _flex_attention_patched
    if _flex_attention_patched:
        return
    if torch.__version__.split("+")[0] != "2.12.1":
        raise RuntimeError("Attention sink precision requires PyTorch 2.12.1")

    from torch._higher_order_ops.utils import registered_hop_fake_fns
    from torch._inductor.ir import FixedLayout
    from torch._inductor.lowering import lowerings, to_dtype

    lowering_module = importlib.import_module(
        "torch._inductor.kernel.flex.flex_attention"
    )
    forward_op = torch.ops.higher_order.flex_attention
    backward_op = torch.ops.higher_order.flex_attention_backward
    original_fake = registered_hop_fake_fns[forward_op]
    original_forward = lowerings[forward_op]
    original_backward = lowerings[backward_op]
    raw_forward = inspect.unwrap(lowering_module.flex_attention)

    def output_layout(device, dtype, size, stride=None, offset=0, is_pinned=False):
        return FixedLayout(device, torch.float32, size, stride, offset, is_pinned)

    # Only this forward lowerer's output layout changes; Q/K/V keep their dtype.
    forward_globals = raw_forward.__globals__.copy()
    forward_globals["FixedLayout"] = output_layout
    fp32_forward = types.FunctionType(
        raw_forward.__code__,
        forward_globals,
        raw_forward.__name__,
        raw_forward.__defaults__,
        raw_forward.__closure__,
    )

    def fake_forward(
        query,
        key,
        value,
        score_mod,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers=(),
        mask_mod_other_buffers=(),
    ):
        result = original_fake(
            query,
            key,
            value,
            score_mod,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )
        if result is NotImplemented:
            return result
        if kernel_options.get("ATTN_SINK_FP32_OUTPUT", False):
            output, logsumexp, max_scores = result
            return output.float(), logsumexp, max_scores
        return result

    def lower_forward(
        query,
        key,
        value,
        subgraph,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ):
        options = kernel_options.copy()
        use_fp32 = options.pop("ATTN_SINK_FP32_OUTPUT", False)
        function = fp32_forward if use_fp32 else original_forward
        return function(
            query,
            key,
            value,
            subgraph,
            block_mask,
            scale,
            options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )

    def lower_backward(
        query,
        key,
        value,
        output,
        logsumexp,
        grad_output,
        grad_logsumexp,
        forward_graph,
        joint_graph,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ):
        options = kernel_options.copy()
        if options.pop("ATTN_SINK_FP32_OUTPUT", False):
            # FP32 output * low-precision dO promotes delta to FP32; dO GEMMs
            # still use the original dtype and need no template changes.
            grad_output = to_dtype(grad_output, query.get_dtype())
        return original_backward(
            query,
            key,
            value,
            output,
            logsumexp,
            grad_output,
            grad_logsumexp,
            forward_graph,
            joint_graph,
            block_mask,
            scale,
            options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )

    registered_hop_fake_fns[forward_op] = fake_forward
    lowerings[forward_op] = lower_forward
    lowerings[backward_op] = lower_backward

    _flex_attention_patched = True


def _call_flex(q, k, v, attn_mask, sinks=None):
    """Accept a BlockMask whose KV length includes the sink when enabled."""
    kernel_options = {}
    if (
        q.is_cuda
        and q.shape[-1] >= 128
        and torch.cuda.get_device_capability(q)[0] == 12
    ):
        kernel_options = {
            "fwd_BLOCK_M": 16,
            "fwd_BLOCK_N": 32,
        }
        if q.dtype in (torch.float16, torch.bfloat16):
            kernel_options.update(
                {
                    "bwd_BLOCK_M1": 32,
                    "bwd_BLOCK_N1": 32,
                    "bwd_BLOCK_M2": 32,
                    "bwd_BLOCK_N2": 32,
                }
            )

    if sinks is None:
        return _flex_attn(q, k, v, block_mask=attn_mask, kernel_options=kernel_options)

    key_length = k.shape[-2]
    k = torch.cat([k, torch.zeros_like(k[..., :1, :])], dim=-2)
    v = torch.cat([v, torch.zeros_like(v[..., :1, :])], dim=-2)

    # Accumulate sink gradients per query to avoid contention on shared heads.
    sink_logits = sinks[None, :, None].expand(q.shape[:3]).contiguous()

    def score_mod(score, b, h, q_idx, kv_idx):
        return torch.where(kv_idx == key_length, sink_logits[b, h, q_idx], score)

    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        # Save the output before rounding so backward computes delta in FP32.
        return _flex_attn(
            q,
            k,
            v,
            score_mod=score_mod,
            block_mask=attn_mask,
            kernel_options={
                **kernel_options,
                "BACKEND": "TRITON",
                "ATTN_SINK_FP32_OUTPUT": True,
            },
        ).to(q.dtype)

    # FP32 softmax can still lose tiny Q/K gradients at extreme sink logit gaps.
    return _flex_attn(
        q,
        k,
        v,
        score_mod=score_mod,
        block_mask=attn_mask,
        kernel_options=kernel_options,
    )


_ATTN_IMPL = {
    "sdpa": _call_sdpa,
    "flex_attention": _call_flex,
}


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = False,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.sinks = nn.Parameter(torch.zeros(n_heads)) if attn_sink else None
        self.attn_gate = attn_gate
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            self.gate_proj = nn.Linear(d_model, gate_dim, bias=bias)

        if qk_norm:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

        if attn_implementation == "flex_attention" and attn_sink:
            _patch_flex_attention()
        self._attn_fn = _ATTN_IMPL[attn_implementation]

    def head_layouts(self) -> dict[nn.Parameter, dict[str, int]]:
        return {
            self.q_proj.weight: {"q": self.d_head},
            self.k_proj.weight: {"k": self.d_head},
            self.v_proj.weight: {"v": self.d_head},
        }

    @classmethod
    def compute_flops(
        cls,
        d_model: int,
        max_seq_len: int,
        n_heads: int,
        bias: bool = False,
        qk_norm: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        head_dim = d_model // n_heads
        n_kv = n_heads
        qkv = 2 * d_model * (n_heads + 2 * n_kv) * head_dim
        if bias:
            qkv += (n_heads + 2 * n_kv) * head_dim
        o = 2 * d_model * d_model + (d_model if bias else 0)
        attn_matmul = 4 * n_heads * head_dim * max_seq_len
        qk = (3 * (n_heads + n_kv) * head_dim) if qk_norm else 0
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            gate = 2 * d_model * gate_dim + (gate_dim if bias else 0)
        return qkv + o + attn_matmul + qk + gate

    @classmethod
    def compute_parameters(
        cls,
        d_model: int,
        n_heads: int,
        bias: bool = False,
        qk_norm: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        head_dim = d_model // n_heads
        n_kv = n_heads
        qkv = d_model * (n_heads + 2 * n_kv) * head_dim
        if bias:
            qkv += (n_heads + 2 * n_kv) * head_dim
        o = d_model * d_model + (d_model if bias else 0)
        qk = (2 * head_dim) if qk_norm else 0  # q_norm + k_norm RMSNorm(head_dim)
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            gate = d_model * gate_dim + (gate_dim if bias else 0)
        return qkv + o + qk + (n_heads if attn_sink else 0) + gate

    def forward(
        self,
        x: torch.Tensor,
        rope: "RoPE" = None,
        position_ids: torch.Tensor = None,
        attn_mask=None,
    ) -> torch.Tensor:
        B, S, H = x.shape
        q = (
            self.q_proj(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        )  # (B, n_heads, S, d_head)
        k = self.k_proj(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q.reshape(-1, S, self.d_head)).view(
                B, self.n_heads, S, self.d_head
            )
            k = self.k_norm(k.reshape(-1, S, self.d_head)).view(
                B, self.n_heads, S, self.d_head
            )

        if rope is not None:
            assert position_ids is not None, (
                "position_ids cannot be None when using RoPE"
            )
            q = rope(q, position_ids=position_ids)
            k = rope(k, position_ids=position_ids)

        out = self._attn_fn(q, k, v, attn_mask, self.sinks)
        if self.attn_gate is not None:
            gate = self.gate_proj(x).sigmoid().reshape(B, S, self.n_heads, -1)
            out = out * gate.transpose(1, 2)
        out = out.transpose(1, 2).reshape(B, S, H)
        return self.attn_dropout(self.o_proj(out))


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
        qk_norm: bool = False,
        bias: bool = False,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_heads // n_kv_heads
        self.d_head = d_model // n_heads
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.sinks = nn.Parameter(torch.zeros(n_heads)) if attn_sink else None
        self.attn_gate = attn_gate
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            self.gate_proj = nn.Linear(d_model, gate_dim, bias=bias)

        if qk_norm:
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)

        if attn_implementation == "flex_attention" and attn_sink:
            _patch_flex_attention()
        self._attn_fn = _ATTN_IMPL[attn_implementation]

    def head_layouts(self) -> dict[nn.Parameter, dict[str, int]]:
        return {
            self.q_proj.weight: {"q": self.d_head},
            self.k_proj.weight: {"k": self.d_head},
            self.v_proj.weight: {"v": self.d_head},
        }

    @classmethod
    def compute_flops(
        cls,
        d_model: int,
        max_seq_len: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        bias: bool = False,
        qk_norm: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        n_kv = n_kv_heads or n_heads
        head_dim = d_model // n_heads
        qkv = 2 * d_model * (n_heads + 2 * n_kv) * head_dim
        if bias:
            qkv += (n_heads + 2 * n_kv) * head_dim
        o = 2 * d_model * d_model + (d_model if bias else 0)
        attn_matmul = 4 * n_heads * head_dim * max_seq_len
        qk = (3 * (n_heads + n_kv) * head_dim) if qk_norm else 0
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            gate = 2 * d_model * gate_dim + (gate_dim if bias else 0)
        return qkv + o + attn_matmul + qk + gate

    @classmethod
    def compute_parameters(
        cls,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        bias: bool = False,
        qk_norm: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        n_kv = n_kv_heads or n_heads
        head_dim = d_model // n_heads
        qkv = d_model * (n_heads + 2 * n_kv) * head_dim
        if bias:
            qkv += (n_heads + 2 * n_kv) * head_dim
        o = d_model * d_model + (d_model if bias else 0)
        qk = (2 * head_dim) if qk_norm else 0  # q_norm + k_norm RMSNorm(head_dim)
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else d_model
            gate = d_model * gate_dim + (gate_dim if bias else 0)
        return qkv + o + qk + (n_heads if attn_sink else 0) + gate

    def forward(
        self,
        x: torch.Tensor,
        rope: "RoPE" = None,
        position_ids: torch.Tensor = None,
        attn_mask=None,
    ) -> torch.Tensor:
        B, S, H = x.shape

        q = (
            self.q_proj(x).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        )  # (B, n_heads, S, d_head)
        k = (
            self.k_proj(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)
        )  # (B, n_kv_heads, S, d_head)
        v = (
            self.v_proj(x).reshape(B, S, self.n_kv_heads, self.d_head).transpose(1, 2)
        )  # (B, n_kv_heads, S, d_head)

        if self.qk_norm:
            q = self.q_norm(q.reshape(-1, S, self.d_head)).view(
                B, self.n_heads, S, self.d_head
            )
            k = self.k_norm(k.reshape(-1, S, self.d_head)).view(
                B, self.n_kv_heads, S, self.d_head
            )

        if rope is not None:
            assert position_ids is not None, (
                "position_ids cannot be None when using RoPE"
            )
            q = rope(q, position_ids)
            k = rope(k, position_ids)

        # Expand KV heads for GQA (expand+reshape avoids memory allocation vs repeat_interleave)
        k = (
            k[:, :, None, :, :]
            .expand(B, self.n_kv_heads, self.n_groups, S, self.d_head)
            .reshape(B, self.n_heads, S, self.d_head)
        )
        v = (
            v[:, :, None, :, :]
            .expand(B, self.n_kv_heads, self.n_groups, S, self.d_head)
            .reshape(B, self.n_heads, S, self.d_head)
        )

        out = self._attn_fn(q, k, v, attn_mask, self.sinks)
        if self.attn_gate is not None:
            gate = self.gate_proj(x).sigmoid().reshape(B, S, self.n_heads, -1)
            out = out * gate.transpose(1, 2)
        out = out.transpose(1, 2).reshape(B, S, H)
        return self.attn_dropout(self.o_proj(out))


class MultiHeadLatentAttention(nn.Module):
    """Multi-head Latent Attention (DeepSeek-V2/V3): low-rank KV/Q with decoupled RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        q_lora_rank: int = 0,
        dropout: float = 0.0,
        bias: bool = False,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank

        if q_lora_rank > 0:
            self.q_a_proj = nn.Linear(d_model, q_lora_rank, bias=bias)
            self.q_a_norm = RMSNorm(q_lora_rank)
            self.q_b_proj = nn.Linear(
                q_lora_rank, n_heads * self.qk_head_dim, bias=bias
            )
        else:
            self.q_proj = nn.Linear(d_model, n_heads * self.qk_head_dim, bias=bias)

        # kv_a_proj emits the latent plus the shared (head-agnostic) rope key.
        self.kv_a_proj = nn.Linear(d_model, kv_lora_rank + qk_rope_head_dim, bias=bias)
        self.kv_a_norm = RMSNorm(kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim), bias=bias
        )
        self.o_proj = nn.Linear(n_heads * v_head_dim, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.sinks = nn.Parameter(torch.zeros(n_heads)) if attn_sink else None
        self.attn_gate = attn_gate
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else n_heads * v_head_dim
            self.gate_proj = nn.Linear(d_model, gate_dim, bias=bias)

        if attn_implementation == "flex_attention" and attn_sink:
            _patch_flex_attention()
        self._attn_fn = _ATTN_IMPL[attn_implementation]

    def head_layouts(self) -> dict[nn.Parameter, dict[str, int]]:
        query = self.q_b_proj if self.q_lora_rank > 0 else self.q_proj
        return {
            query.weight: {"q": self.qk_head_dim},
            self.kv_b_proj.weight: {"k": self.qk_nope_head_dim, "v": self.v_head_dim},
        }

    @classmethod
    def compute_flops(
        cls,
        d_model: int,
        max_seq_len: int,
        n_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        q_lora_rank: int = 0,
        bias: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        qk_head = qk_nope_head_dim + qk_rope_head_dim
        b = lambda out: out if bias else 0  # noqa: E731
        if q_lora_rank > 0:
            q = (
                2 * d_model * q_lora_rank
                + b(q_lora_rank)
                + 3 * q_lora_rank  # q_a_norm
                + 2 * q_lora_rank * (n_heads * qk_head)
                + b(n_heads * qk_head)
            )
        else:
            q = 2 * d_model * (n_heads * qk_head) + b(n_heads * qk_head)
        kv_a = (
            2 * d_model * (kv_lora_rank + qk_rope_head_dim)
            + b(kv_lora_rank + qk_rope_head_dim)
            + 3 * kv_lora_rank  # kv_a_norm
        )
        kv_b = 2 * kv_lora_rank * (n_heads * (qk_nope_head_dim + v_head_dim)) + b(
            n_heads * (qk_nope_head_dim + v_head_dim)
        )
        o = 2 * (n_heads * v_head_dim) * d_model + b(d_model)
        attn_matmul = (
            2 * n_heads * qk_head * max_seq_len + 2 * n_heads * v_head_dim * max_seq_len
        )
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else n_heads * v_head_dim
            gate = 2 * d_model * gate_dim + (gate_dim if bias else 0)
        return q + kv_a + kv_b + o + attn_matmul + gate

    @classmethod
    def compute_parameters(
        cls,
        d_model: int,
        n_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        q_lora_rank: int = 0,
        bias: bool = False,
        dropout: float = 0.0,
        attn_implementation: str = "flex_attention",
        attn_sink: bool = False,
        attn_gate: str | None = None,
    ) -> int:
        qk_head = qk_nope_head_dim + qk_rope_head_dim
        b = lambda out: out if bias else 0  # noqa: E731
        if q_lora_rank > 0:
            q = (
                d_model * q_lora_rank
                + b(q_lora_rank)
                + q_lora_rank  # q_a_norm weight
                + q_lora_rank * (n_heads * qk_head)
                + b(n_heads * qk_head)
            )
        else:
            q = d_model * (n_heads * qk_head) + b(n_heads * qk_head)
        kv_a = (
            d_model * (kv_lora_rank + qk_rope_head_dim)
            + b(kv_lora_rank + qk_rope_head_dim)
            + kv_lora_rank  # kv_a_norm weight
        )
        kv_b = kv_lora_rank * (n_heads * (qk_nope_head_dim + v_head_dim)) + b(
            n_heads * (qk_nope_head_dim + v_head_dim)
        )
        o = (n_heads * v_head_dim) * d_model + b(d_model)
        gate = 0
        if attn_gate is not None:
            gate_dim = n_heads if attn_gate == "headwise" else n_heads * v_head_dim
            gate = d_model * gate_dim + (gate_dim if bias else 0)
        return q + kv_a + kv_b + o + (n_heads if attn_sink else 0) + gate

    def forward(
        self,
        x: torch.Tensor,
        rope: "RoPE" = None,
        position_ids: torch.Tensor = None,
        attn_mask=None,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        H = self.n_heads

        if self.q_lora_rank > 0:
            q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        else:
            q = self.q_proj(x)
        q = q.view(B, S, H, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed = self.kv_a_proj(x)
        c_kv, k_rope = compressed.split(
            [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        # (B, 1, S, qk_rope_head_dim), shared across heads
        k_rope = k_rope.view(B, S, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = self.kv_b_proj(self.kv_a_norm(c_kv))
        kv = kv.view(B, S, H, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        if rope is not None:
            assert position_ids is not None, (
                "position_ids cannot be None when using RoPE"
            )
            q_rope = rope(q_rope, position_ids)
            k_rope = rope(k_rope, position_ids)

        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(B, H, S, self.qk_rope_head_dim)], dim=-1)

        out = self._attn_fn(q, k, v, attn_mask, self.sinks)
        if self.attn_gate is not None:
            gate = self.gate_proj(x).sigmoid().reshape(B, S, self.n_heads, -1)
            out = out * gate.transpose(1, 2)
        out = out.transpose(1, 2).reshape(B, S, H * self.v_head_dim)
        return self.attn_dropout(self.o_proj(out))


ATTN_REGISTRY = {
    "mha": MultiHeadAttention,
    "gqa": GroupedQueryAttention,
    "mla": MultiHeadLatentAttention,
}
