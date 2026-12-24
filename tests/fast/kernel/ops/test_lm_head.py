import pytest
import torch

from src.kernel.ops.lm_head import fused_linear_cross_entropy

INVALID_ARGUMENTS = [
    {"hidden": (8,)},
    {"weight": (16, 7)},
    {"weight": (0, 8)},
    {"bias": (15,)},
    {"labels": (4, 2)},
    {"labels_dtype": torch.float32},
    {"weight_dtype": torch.float16},
    {"weight_dtype": torch.int64},
    {"smoothing": 1.1},
    {"chunk_size": 0},
]


@pytest.mark.parametrize("case", INVALID_ARGUMENTS)
def test_fused_linear_cross_entropy_raise_error(case):
    hidden = torch.zeros(case.get("hidden", (2, 4, 8)))
    weight = torch.zeros(
        case.get("weight", (16, 8)), dtype=case.get("weight_dtype", torch.float32)
    )
    labels = torch.zeros(
        case.get("labels", (2, 4)), dtype=case.get("labels_dtype", torch.long)
    )
    bias = torch.zeros(case.get("bias", (16,)))
    with pytest.raises(ValueError):
        fused_linear_cross_entropy(
            hidden,
            weight,
            labels,
            bias,
            label_smoothing=case.get("smoothing", 0.1),
            chunk_size=case.get("chunk_size", 16),
        )
