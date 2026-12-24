from src.model.transformer import TransformerLM


def build_model(config):
    return TransformerLM(
        config.model,
        max_seq_len=config.max_seq_len,
        loss_fn=config.training.loss_fn,
        fused_linear_cross_entropy=config.training.fused_linear_cross_entropy,
    )
