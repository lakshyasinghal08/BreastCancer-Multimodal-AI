"""BreastCancer-Multimodal-AI modular research framework."""

import os as _os

# Guard against broken PEP-420 empty namespace packages (e.g. gmpy2) breaking torch._dynamo -> sympy/mpmath,
# and Anaconda Windows dual OpenMP runtime conflict (torch + MKL numpy/matplotlib).
_os.environ.setdefault("MPMATH_NOGMPY", "1")
_os.environ.setdefault("SYMPY_GROUND_TYPES", "python")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "1.0.0"
