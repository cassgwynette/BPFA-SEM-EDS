"""Fast block-diagonal linear algebra for BPFA.

This module replaces the per-atom ``blockinv`` + ``blockchol`` pair used by
``bpfa.block_ops`` with a single Cholesky factorisation and triangular solves.

For a symmetric positive-definite matrix ``Sigma`` with upper Cholesky factor
``U`` (``Sigma = U.T @ U``):

* ``Sigma @ x = b``  is solved with two triangular solves, and
* ``Sigma^{-1} @ b`` is obtained without ever forming ``Sigma^{-1}``.

The inverse of the GP prior covariance ``R`` is still needed once, to build the
posterior precision ``P * R^{-1} * tao``; that one-off inverse is provided by
:func:`block_inv`.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular


def _block_view(n: int, patch_size: int) -> tuple[int, int]:
    """Return ``(n_blocks, nband)`` for an ``n x n`` block-diagonal matrix."""
    n_blocks = patch_size ** 2
    if n % n_blocks:
        raise ValueError(
            f"matrix size {n} is not divisible by patch_size**2={n_blocks}."
        )
    return n_blocks, n // n_blocks


def block_inv(A: np.ndarray, patch_size: int) -> np.ndarray:
    """Invert a block-diagonal matrix (one-off use for the GP prior).

    This is only used to form ``R^{-1}`` once per run.  It is *not* part of the
    per-atom Gibbs update any more; see :func:`block_chol` and
    :func:`block_chol_solve`.
    """
    n = A.shape[0]
    n_blocks, nband = _block_view(n, patch_size)
    A_inv = np.zeros_like(A)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        A_inv[sl, sl] = np.linalg.inv(A[sl, sl])
    return A_inv


def _chol_block(block: np.ndarray) -> np.ndarray:
    """Upper Cholesky factor of one block, with a jitter fallback."""
    try:
        return np.linalg.cholesky(block).T
    except np.linalg.LinAlgError:
        # float32 (or an ill-conditioned block) can fail; retry in float64 with
        # a small relative jitter before giving up.
        b64 = block.astype(np.float64, copy=False)
        scale = float(np.mean(np.abs(np.diag(b64)))) or 1.0
        eye = np.eye(b64.shape[0], dtype=np.float64)
        for rel in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
            try:
                L = np.linalg.cholesky(b64 + rel * scale * eye)
                return L.astype(block.dtype, copy=False).T
            except np.linalg.LinAlgError:
                continue
        raise


def block_chol(A: np.ndarray, patch_size: int) -> np.ndarray:
    """Return the block-diagonal upper Cholesky factor ``U``.

    Each diagonal block satisfies ``A_block = U_block.T @ U_block``.
    """
    n = A.shape[0]
    n_blocks, nband = _block_view(n, patch_size)
    U = np.zeros_like(A)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        U[sl, sl] = _chol_block(A[sl, sl])
    return U


def block_chol_solve(
    U: np.ndarray,
    B: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Solve ``Sigma @ X = B`` given ``U`` with ``Sigma = U.T @ U``.

    ``U`` is the Cholesky factor of the *precision* matrix and ``Sigma`` is its
    inverse (the covariance).  ``B`` may be one-dimensional (a single
    right-hand side) or two-dimensional (one column per right-hand side).  The
    result has the same shape as ``B``.
    """
    n = U.shape[0]
    n_blocks, nband = _block_view(n, patch_size)
    B = np.asarray(B)
    X = np.empty_like(B)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        Ub = U[sl, sl]
        # y = U^{-T} B, then x = U^{-1} y = (U.T U)^{-1} B.
        y = solve_triangular(
            Ub.T, B[sl], lower=True, check_finite=False
        )
        X[sl] = solve_triangular(
            Ub, y, lower=False, check_finite=False
        )
    return X


def block_chol_cov_factor(
    U: np.ndarray,
    B: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Apply the covariance factor ``U^{-1}`` per block.

    With ``U`` the Cholesky factor of the precision ``Sigma^{-1} = U.T @ U``,
    the covariance is ``Sigma = U^{-1} U^{-T}``.  If ``eps ~ N(0, I)`` then
    ``X = U^{-1} eps`` has covariance ``Sigma``.  This solves ``U X = B`` with
    a triangular solve, so it is the sampling counterpart of
    :func:`block_chol_solve` and never forms an inverse.
    """
    n = U.shape[0]
    n_blocks, nband = _block_view(n, patch_size)
    B = np.asarray(B)
    X = np.empty_like(B)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        X[sl] = solve_triangular(
            U[sl, sl], B[sl], lower=False, check_finite=False
        )
    return X
