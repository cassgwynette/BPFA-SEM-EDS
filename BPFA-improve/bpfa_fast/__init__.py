"""bpfa_fast -- optimised BPFA sampler (drop-in for ``bpfa``).

This package reuses the reference implementation's patch vectorisation, GP
covariance and image-folding routines, and replaces only the Gibbs sweep with a
version that uses bounded BLAS threading, Cholesky solves (no per-atom inverse)
and float32 working arrays.

Nothing in the original ``BPFA-python`` package is imported with side effects;
the modules are used read-only.
"""

from __future__ import annotations

import pathlib
import sys

# Make the sibling BPFA-python checkout importable when this package is used
# without the editable install (e.g. running from a fresh clone).
try:  # pragma: no cover - path bootstrap
    import bpfa as _bpfa  # noqa: F401
except ImportError:  # pragma: no cover - path bootstrap
    _root = pathlib.Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_root / "BPFA-python"))
    import bpfa as _bpfa  # noqa: F401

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
