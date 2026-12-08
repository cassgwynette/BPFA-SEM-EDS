"""bpfa_fast -- optimised BPFA sampler (drop-in for ``bpfa``).

This package is self-contained: the reference implementation's patch
vectorisation, GP covariance and image-folding routines are vendored here
(``cov_matrix.py``, ``vectorize_patch.py``, ``inpainting_output.py`, originally
from ``BPFA-dep/bpfa``), and only the Gibbs sweep is replaced with a version
that uses bounded BLAS threading, Cholesky solves (no per-atom inverse) and
float32 working arrays.
"""

from __future__ import annotations

from .block_ops import (
    block_chol,
    block_chol_cov_factor,
    block_chol_solve,
    block_inv,
)
from .bpfa_gp import bpfa_gp
from .bpfa import bpfa

__all__ = [
    "bpfa",
    "bpfa_gp",
    "block_chol",
    "block_chol_cov_factor",
    "block_chol_solve",
    "block_inv",
]
