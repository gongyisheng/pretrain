import math

import pytest
import torch

from src.layers.attention import ATTN_REGISTRY, GroupedQueryAttention
from src.layers.mlp import DenseMLPBlock
from src.model import build_model
from src.model.transformer import TransformerLM
from src.utils.config import INIT_DISTRIBUTIONS, INIT_METHODS, ModelConfig, TrainConfig
from tests.fast.layers.helper import (
    ATTN_IMPLEMENTATION,
    make_attn_mask,
    skip_if_unsupported,
)

INITIALIZATION_METHODS = sorted(INIT_METHODS)
INITIALIZATION_DISTRIBUTIONS = sorted(INIT_DISTRIBUTIONS)
INITIALIZATION_STDS = [0.005, 0.037, 0.08]


@pytest.mark.parametrize("method", INITIALIZATION_METHODS)
@pytest.mark.parametrize("distribution", INITIALIZATION_DISTRIBUTIONS)
@pytest.mark.parametrize("init_std", INITIALIZATION_STDS)
def test_transformer_lm_initialization(method, distribution, init_std):
    config = ModelConfig(
        d_model=64,
        n_layers=2,
        vocab_size=192,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "bias": True,
                    "qk_norm": True,
                    "attn_gate": "elementwise",
                    "attn_sink": True,
                    "attn_implementation": "flex_attention",
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "intermediate_size": 96,
                    "bias": True,
                    "activation_cls": "swiglu",
                    "n_routed_experts": 3,
                    "n_routed_experts_per_token": 2,
                    "n_shared_experts": 2,
                    "expert_bias": True,
                },
            }
        ],
        norm_cls="layernorm",
        pos_emb_cls="learned",
        residual_cls="attn_res",
        tie_word_embeddings=False,
        lm_head_bias=True,
        init_method=method,
        init_distribution=distribution,
        init_std=init_std,
    )
    torch.manual_seed(173)
    model = TransformerLM(config, max_seq_len=16)
    config.init_std = 1.0
    torch.manual_seed(173)
    unit_std = TransformerLM(config, max_seq_len=16)
    reference = unit_std
    if method != "fixed":
        config.init_method = "fixed"
        torch.manual_seed(173)
        reference = TransformerLM(config, max_seq_len=16)

    for name, parameter in model.named_parameters():
        reference_parameter = reference.get_parameter(name)
        randomized = parameter.ndim >= 2 and (
            name.endswith(".weight")
            or name.rsplit(".", 1)[-1] in ("expert_up", "expert_gate", "expert_down")
        )
        if not randomized:
            expected = (
                torch.ones_like(parameter)
                if name.endswith(".weight")
                else torch.zeros_like(parameter)
            )
            assert torch.equal(parameter, expected), name
            continue
        uses_fan_std = (
            method != "fixed"
            and (".attn." in name or ".mlp." in name)
            and ".router." not in name
        )
        std = init_std
        if uses_fan_std:
            fan_out, fan_in = parameter.shape[-2:]
            std = {
                "lecun": 1 / math.sqrt(fan_in),
                "xavier": math.sqrt(2 / (fan_in + fan_out)),
                "kaiming": math.sqrt(2 / fan_in),
            }[method]
            assert torch.equal(parameter, unit_std.get_parameter(name)), name
        torch.testing.assert_close(
            parameter, reference_parameter * std, atol=4.2e-7, rtol=0, msg=name
        )
        if distribution == "uniform":
            assert parameter.abs().max() <= math.sqrt(3) * std
    assert all(
        torch.equal(buffer, reference.get_buffer(name))
        for name, buffer in model.named_buffers()
    )


def test_transformer_lm_initialization_defaults():
    config = _qwen3_cfg("sdpa").model
    torch.manual_seed(173)
    default = TransformerLM(config, max_seq_len=16)
    config.init_method = "fixed"
    config.init_distribution = "normal"
    config.init_std = 0.02
    torch.manual_seed(173)
    explicit = TransformerLM(config, max_seq_len=16)
    assert all(
        torch.equal(value, explicit.state_dict()[name])
        for name, value in default.state_dict().items()
    )


def test_transformer_lm_initialization_forward():
    config = _qwen3_cfg("sdpa")
    config.model.init_method = "kaiming"
    config.model.init_distribution = "uniform"
    config.model.tie_word_embeddings = True
    model = build_model(config)
    assert model.token_emb.weight is model.lm_head.weight
    inputs = torch.randint(0, config.model.vocab_size, (2, 8))
    positions = torch.arange(8).expand(2, 8)
    logits = model(inputs, positions, [None] * config.model.n_layers).logits
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def _cfg(max_seq_len=32, **model_over):
    base = dict(
        d_model=64,
        n_layers=2,
        vocab_size=256,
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
        pos_emb_kwargs={"rope_theta": 1e4},
    )
    base.update(model_over)
    return TrainConfig(max_seq_len=max_seq_len, model=ModelConfig(**base))


def test_compute_flops_sums_components():
    cfg = (
        _cfg()
    )  # gqa(n_heads=4,n_kv=2) + dense gated, d_model=64, L=2, T=32, vocab=256
    m = cfg.model
    attn = GroupedQueryAttention.compute_flops(64, 32, **m.resolve_attn(0)[1])
    mlp = DenseMLPBlock.compute_flops(
        64, **m.resolve_mlp(0)[1]
    )  # mlp flops are seq-len-independent
    per_layer = attn + mlp + 2 * 3 * 64  # + two RMSNorms
    expected = 2 * per_layer + 3 * 64 + 2 * 64 * 256  # final norm + lm_head
    assert TransformerLM.compute_flops(m, cfg.max_seq_len) == expected


def _gpt2_cfg(impl):
    return _cfg(
        attn=[
            {
                "attn_cls": "mha",
                "attn_kwargs": {
                    "n_heads": 2,
                    "qk_norm": False,
                    "bias": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {"activation_cls": "gelu", "bias": True},
            }
        ],
        norm_cls="layernorm",
        pos_emb_cls="learned",
        pos_emb_kwargs={},
    )


def _qwen3_cfg(impl):
    return _cfg(
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "qk_norm": True,
                    "attn_implementation": impl,
                },
            }
        ],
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
        pos_emb_kwargs={"rope_theta": 1e4},
    )


def _moe_cfg(impl):
    return _cfg(
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "qk_norm": True,
                    "attn_implementation": impl,
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "intermediate_size": 64,
                    "n_routed_experts": 4,
                    "aux_loss": True,
                    "aux_loss_coef": 1e-3,
                    "n_routed_experts_per_token": 2,
                    "activation_cls": "swiglu",
                },
            }
        ],
        norm_cls="rmsnorm",
        pos_emb_cls="rope",
        pos_emb_kwargs={"rope_theta": 1e4},
    )


def _pos(B, S):
    return torch.arange(S).unsqueeze(0).expand(B, S)


@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
def test_gpt2_style_forward_shape_and_no_aux(impl, device):
    skip_if_unsupported(impl, device)
    model = build_model(_gpt2_cfg(impl))
    x = torch.randint(0, 256, (2, 16))
    pos = _pos(2, 16)
    attn_mask, _ = make_attn_mask("causal", impl, pos, torch.float32)
    output = model(x, position_ids=pos, attn_masks=[attn_mask] * model.config.n_layers)
    assert output.logits.shape == (2, 16, model.padded_vocab_size)
    assert output.loss is None
    assert output.aux_loss is None


def test_gpt2_style_weight_tying():
    model = build_model(_gpt2_cfg("sdpa"))
    assert model.lm_head.weight is model.token_emb.weight


@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
def test_qwen3_style_forward_no_aux(impl, device):
    skip_if_unsupported(impl, device)
    model = build_model(_qwen3_cfg(impl))
    x = torch.randint(0, 256, (2, 8))
    pos = _pos(2, 8)
    attn_mask, _ = make_attn_mask("causal", impl, pos, torch.float32)
    output = model(x, position_ids=pos, attn_masks=[attn_mask] * model.config.n_layers)
    assert output.logits.shape == (2, 8, model.padded_vocab_size)
    assert output.loss is None
    assert output.aux_loss is None


@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
def test_moe_forward_returns_aux(impl, device):
    skip_if_unsupported(impl, device)
    model = build_model(_moe_cfg(impl))
    x = torch.randint(0, 256, (2, 8))
    pos = _pos(2, 8)
    attn_mask, _ = make_attn_mask("causal", impl, pos, torch.float32)
    output = model(x, position_ids=pos, attn_masks=[attn_mask] * model.config.n_layers)
    assert output.logits.shape == (2, 8, model.padded_vocab_size)
    assert output.loss is None
    assert output.aux_loss is not None
    assert output.aux_loss.ndim == 0
    assert output.aux_loss.item() >= 0.0


def test_forward_meta_follows_training_mode():
    from src.layers.mlp import SparseMoEBlock

    model = build_model(_moe_cfg("sdpa"))
    blocks = [m for m in model.modules() if isinstance(m, SparseMoEBlock)]
    assert len(blocks) == model.config.n_layers

    model.train()
    meta = model.forward_meta()
    assert len(meta) == model.config.n_layers
    # train mode -> each dict's expert_load is the block's own buffer (identity)
    assert meta[0]["expert_load"] is blocks[0].expert_load.train_load
    assert all(m["expert_load"].shape == (4,) for m in meta)

    model.eval()
    assert model.forward_meta()[0]["expert_load"] is blocks[0].expert_load.eval_load


def test_forward_meta_empty_for_dense():
    model = build_model(_qwen3_cfg("sdpa"))
    assert model.forward_meta() == []


@pytest.mark.parametrize("impl", ATTN_IMPLEMENTATION)
@pytest.mark.parametrize("first_attn_sink", [False, True])
@pytest.mark.parametrize("second_attn_sink", [False, True])
def test_transformer_lm_forward_intra_doc(
    impl, first_attn_sink, second_attn_sink, device
):
    """Intra-doc mask: modifying doc0 tokens must not change doc1 outputs."""
    skip_if_unsupported(impl, device)
    if impl == "sdpa" and (first_attn_sink or second_attn_sink):
        pytest.skip("attn_sink requires flex_attention")

    torch.manual_seed(0)
    model = build_model(
        _cfg(
            attn=[
                {
                    "attn_cls": "gqa",
                    "attn_kwargs": {
                        "n_heads": 4,
                        "n_kv_heads": 2,
                        "qk_norm": True,
                        "attn_implementation": impl,
                        "attn_sink": attn_sink,
                    },
                    "layer_idx": [layer_idx],
                }
                for layer_idx, attn_sink in enumerate(
                    (first_attn_sink, second_attn_sink)
                )
            ]
        )
    )
    model.eval()

    x = torch.randint(1, 256, (1, 8))
    x[0, 3] = 0  # eot: doc0=[0..3], doc1=[4..7]
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
    attn_masks = [
        make_attn_mask(
            "intra_doc", impl, position_ids, torch.float32, attn_sink=attn_sink
        )[0]
        for attn_sink in (first_attn_sink, second_attn_sink)
    ]

    base = model(x, position_ids=position_ids, attn_masks=attn_masks).logits

    x2 = x.clone()
    x2[0, :3] = torch.randint(1, 256, (3,))
    modified = model(x2, position_ids=position_ids, attn_masks=attn_masks).logits

    assert torch.equal(base[0, 4:], modified[0, 4:])
    assert not torch.equal(base[0, :3], modified[0, :3])


def test_transformer_matches_hf_qwen3_with_copied_weights():
    """Unified TransformerLM (Qwen3 config) matches HF Qwen3ForCausalLM logits.

    HF weights are copied layer-by-layer; vocab_size=256 (multiple of 128) so
    our padding doesn't kick in.
    """
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    vocab_size = 256
    d_model, n_layers, n_heads, n_kv_heads = 64, 2, 4, 2
    intermediate_size, max_seq_len, rope_theta = 128, 32, 10000.0
    d_head = d_model // n_heads

    our_cfg = ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        vocab_size=vocab_size,
        attn=[
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "qk_norm": True,
                    "attn_implementation": "sdpa",  # CPU test; flex requires CUDA
                },
            }
        ],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {
                    "intermediate_size": intermediate_size,
                    "activation_cls": "swiglu",
                },
            }
        ],
        norm_cls="rmsnorm",
        pos_emb_cls="rope",
        pos_emb_kwargs={"rope_theta": rope_theta},
    )
    ours = TransformerLM(our_cfg, max_seq_len=max_seq_len)
    ours.eval()

    hf_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=intermediate_size,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        head_dim=d_head,
        max_position_embeddings=max_seq_len,
        rope_theta=rope_theta,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    hf = Qwen3ForCausalLM(hf_cfg)
    hf.eval()

    with torch.no_grad():
        ours.token_emb.weight.copy_(hf.model.embed_tokens.weight)
        for i in range(n_layers):
            hf_layer = hf.model.layers[i]
            our_block = ours.blocks[i]
            our_block.norm1.weight.copy_(hf_layer.input_layernorm.weight)
            our_block.attn.q_proj.weight.copy_(hf_layer.self_attn.q_proj.weight)
            our_block.attn.k_proj.weight.copy_(hf_layer.self_attn.k_proj.weight)
            our_block.attn.v_proj.weight.copy_(hf_layer.self_attn.v_proj.weight)
            our_block.attn.o_proj.weight.copy_(hf_layer.self_attn.o_proj.weight)
            our_block.attn.q_norm.weight.copy_(hf_layer.self_attn.q_norm.weight)
            our_block.attn.k_norm.weight.copy_(hf_layer.self_attn.k_norm.weight)
            our_block.norm2.weight.copy_(hf_layer.post_attention_layernorm.weight)
            our_block.mlp.gate_proj.weight.copy_(hf_layer.mlp.gate_proj.weight)
            our_block.mlp.up_proj.weight.copy_(hf_layer.mlp.up_proj.weight)
            our_block.mlp.down_proj.weight.copy_(hf_layer.mlp.down_proj.weight)
        ours.ln_f.weight.copy_(hf.model.norm.weight)

    B, S = 1, 8
    input_ids = torch.randint(0, vocab_size, (B, S))
    position_ids = torch.arange(S).unsqueeze(0).expand(B, -1)

    our_logits = ours(
        input_ids, position_ids=position_ids, attn_masks=[None] * n_layers
    ).logits
    hf_logits = hf(input_ids=input_ids, position_ids=position_ids).logits

    assert our_logits.shape == hf_logits.shape
    assert torch.allclose(our_logits, hf_logits, atol=1e-4)


def test_mixed_dense_first_moe_rest_builds_and_counts():
    cfg = ModelConfig(
        d_model=64,
        n_layers=4,
        vocab_size=256,
        attn=[{"attn_cls": "gqa", "attn_kwargs": {"n_heads": 4, "n_kv_heads": 2}}],
        mlp=[
            {
                "mlp_cls": "dense",
                "mlp_kwargs": {"intermediate_size": 128},
                "layer_idx": [0],
            },
            {
                "mlp_cls": "moe",
                "mlp_kwargs": {
                    "intermediate_size": 128,
                    "n_routed_experts": 4,
                    "n_routed_experts_per_token": 2,
                    "expert_bias": True,
                },
            },
        ],
    )
    model = TransformerLM(cfg, max_seq_len=32)
    # layer 0 is dense, layers 1-3 are MoE
    from src.layers.mlp import DenseMLPBlock, SparseMoEBlock

    assert isinstance(model.blocks[0].mlp, DenseMLPBlock)
    assert all(isinstance(model.blocks[i].mlp, SparseMoEBlock) for i in (1, 2, 3))
    # analytic total param count matches the live model exactly
    live = sum(p.numel() for p in model.parameters())
    analytic = model.compute_parameters(cfg, max_seq_len=32)["total"]
    assert analytic == live
    # only the 3 MoE layers expose forward_meta
    x = torch.randint(0, 256, (2, 8))
    pos = torch.arange(8).unsqueeze(0).expand(2, 8)
    model(x, position_ids=pos, attn_masks=[None] * cfg.n_layers)
    assert len(model.forward_meta()) == 3


def test_mixed_attn_builds_and_counts():
    cfg = ModelConfig(
        d_model=64,
        n_layers=4,
        vocab_size=256,
        attn=[
            {
                "attn_cls": "mha",
                "attn_kwargs": {
                    "n_heads": 4,
                    "attn_gate": None,
                    "attn_implementation": "sdpa",
                },
                "layer_idx": [0],
            },
            {
                "attn_cls": "mla",
                "attn_kwargs": {
                    "n_heads": 4,
                    "qk_rope_head_dim": 16,
                    "v_head_dim": 32,
                    "attn_gate": "elementwise",
                    "attn_implementation": "sdpa",
                },
                "layer_idx": [1],
            },
            {
                "attn_cls": "gqa",
                "attn_kwargs": {
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "attn_gate": "headwise",
                    "attn_implementation": "sdpa",
                },
            },
        ],
        mlp=[{"mlp_cls": "dense", "mlp_kwargs": {"intermediate_size": 128}}],
        pos_emb_cls="rope",
    )
    model = TransformerLM(cfg, max_seq_len=32)
    for index, block in enumerate(model.blocks):
        cls, kwargs = cfg.resolve_attn(index)
        assert isinstance(block.attn, ATTN_REGISTRY[cls])
        if kwargs["attn_gate"] is None:
            assert "gate_proj" not in dict(block.attn.named_modules())
        else:
            assert isinstance(block.attn.gate_proj, torch.nn.Linear)
    assert model.compute_parameters(cfg, max_seq_len=32)["total"] == sum(
        p.numel() for p in model.parameters()
    )
    ungated_cfg = ModelConfig(
        **{
            **TrainConfig(model=cfg).to_dict()["model"],
            "attn": [
                {**item, "attn_kwargs": {**item["attn_kwargs"], "attn_gate": None}}
                for item in cfg.attn
            ],
        }
    )
    gate_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if ".attn.gate_proj." in name
    )
    assert (
        model.compute_parameters(cfg, 32)["total"]
        - model.compute_parameters(ungated_cfg, 32)["total"]
        == gate_parameters
    )
    assert (
        model.compute_flops(cfg, 32) - model.compute_flops(ungated_cfg, 32)
        == 2 * gate_parameters
    )
    x = torch.randint(0, 256, (2, 8))
    positions = torch.arange(8).unsqueeze(0).expand(2, 8)
    logits = model(x, position_ids=positions, attn_masks=[None] * cfg.n_layers).logits
    assert logits.shape == (2, 8, 256)
    logits.square().mean().backward()
    for block in model.blocks:
        if hasattr(block.attn, "gate_proj"):
            assert torch.count_nonzero(block.attn.gate_proj.weight.grad)


def test_mixed_attn_rope_headdim_mismatch_raises():
    # Validation lives in ModelConfig, so it raises at config construction.
    with pytest.raises(ValueError, match="rope head-dim"):
        ModelConfig(
            d_model=64,
            n_layers=2,
            vocab_size=256,
            attn=[
                {
                    "attn_cls": "gqa",
                    "attn_kwargs": {"n_heads": 4},
                    "layer_idx": [0],
                },  # head_dim 16
                {
                    "attn_cls": "mla",
                    "attn_kwargs": {"n_heads": 4, "qk_rope_head_dim": 8},
                },  # rope dim 8
            ],
            mlp=[{"mlp_cls": "dense", "mlp_kwargs": {"intermediate_size": 128}}],
            pos_emb_cls="rope",
        )


def _qwen3_loss_case(tied, fused_linear_cross_entropy):
    torch.manual_seed(13)
    config = _qwen3_cfg("sdpa")
    config.model.tie_word_embeddings = tied
    config.model.lm_head_bias = True
    config.training.fused_linear_cross_entropy = fused_linear_cross_entropy
    model = build_model(config)
    tokens = torch.randint(0, config.model.vocab_size, (2, 8))
    labels = tokens.roll(-1, dims=1)
    labels[:, -1] = -100
    inputs = (tokens, _pos(2, 8), [None] * config.model.n_layers)
    return model, inputs, labels


@pytest.mark.parametrize("fused_linear_cross_entropy", [True, False])
def test_transformer_lm_forward_outputs(fused_linear_cross_entropy):
    model, inputs, labels = _qwen3_loss_case(
        tied=True, fused_linear_cross_entropy=fused_linear_cross_entropy
    )
    head_shapes = []
    model.lm_head.register_forward_hook(
        lambda module, inputs, output: head_shapes.append(output.shape)
    )
    default = model(*inputs, labels=labels)
    assert default.logits.shape == (2, 8, model.padded_vocab_size)
    assert default.loss is None
    assert default.aux_loss is None

    both = model(*inputs, return_loss=True, labels=labels)
    assert torch.equal(both.logits, default.logits)
    assert both.loss.ndim == 0
    assert head_shapes == [default.logits.shape] * 2

    head_shapes.clear()
    loss_only = model(*inputs, return_logits=False, return_loss=True, labels=labels)
    assert loss_only.logits is None
    assert loss_only.loss.ndim == 0
    assert loss_only.aux_loss is None
    assert head_shapes == ([] if fused_linear_cross_entropy else [default.logits.shape])


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("fused_linear_cross_entropy", [True, False])
def test_transformer_lm_forward_precision(tied, fused_linear_cross_entropy):
    model, inputs, labels = _qwen3_loss_case(tied, fused_linear_cross_entropy)
    both = model(*inputs, return_loss=True, labels=labels, label_smoothing=0.1)
    loss_only = model(
        *inputs,
        return_logits=False,
        return_loss=True,
        labels=labels,
        label_smoothing=0.1,
    )
    reference = torch.nn.functional.cross_entropy(
        both.logits.flatten(0, 1), labels.flatten(), label_smoothing=0.1
    )
    torch.testing.assert_close(both.loss, reference, rtol=0, atol=2.2e-6)
    torch.testing.assert_close(loss_only.loss, reference, rtol=0, atol=2.2e-6)
    if not fused_linear_cross_entropy:
        assert torch.equal(loss_only.loss, both.loss)

    expected = torch.autograd.grad(reference, model.parameters())
    actual = torch.autograd.grad(loss_only.loss, model.parameters())
    torch.testing.assert_close(actual, expected, rtol=0, atol=6.3e-7)


def test_transformer_lm_forward_outputs_raise_error():
    config = _qwen3_cfg("sdpa")
    model = build_model(config)
    tokens = torch.zeros((1, 8), dtype=torch.long)
    positions = torch.arange(8)[None]
    masks = [None] * config.model.n_layers
    for return_logits, return_loss in [(False, False), (False, True), (True, True)]:
        with pytest.raises(ValueError):
            model(
                tokens,
                positions,
                masks,
                return_logits=return_logits,
                return_loss=return_loss,
            )
