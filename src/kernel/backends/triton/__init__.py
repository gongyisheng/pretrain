# Import implementation modules to register kernels.
from . import gemm as _gemm  # noqa: F401
from . import hadamard as _hadamard  # noqa: F401
from . import lm_head as _lm_head  # noqa: F401
from . import quantize as _quantize  # noqa: F401
