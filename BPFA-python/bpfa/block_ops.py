"""
block_ops.py
------------
Block-diagonal matrix operations.

MATLAB originals: blockinv.m, blockchol.m
  by Zhengming Xing, Duke University
"""

import numpy as np


def blockinv(A: np.ndarray, patch_size: int) -> np.ndarray:
    """Invert a block-diagonal matrix.

    The matrix ``A`` is assumed to have ``patch_size**2`` equal-sized diagonal
    blocks of shape ``(nband, nband)`` where ``nband = n / patch_size**2`` and
    ``n = A.shape[0]``.

    Parameters
    ----------
    A:
        Square block-diagonal matrix of shape ``(n, n)``.
    patch_size:
        Spatial patch side length.  The number of blocks equals
        ``patch_size**2``.

    Returns
    -------
    np.ndarray
        Inverse of ``A``, same shape.
    """
    n = A.shape[0]
    n_blocks = patch_size ** 2
    nband = n // n_blocks

    A_inv = np.zeros_like(A)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        A_inv[sl, sl] = np.linalg.inv(A[sl, sl])
    return A_inv


def blockchol(A: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute the Cholesky factor of a block-diagonal matrix.

    Returns the upper-triangular Cholesky factor ``U`` for each block so that
    each block satisfies ``A_block = U_block.T @ U_block`` (matching MATLAB's
    ``chol`` convention, which returns the upper factor).

    Parameters
    ----------
    A:
        Square positive-definite block-diagonal matrix of shape ``(n, n)``.
    patch_size:
        Spatial patch side length.  The number of blocks equals
        ``patch_size**2``.

    Returns
    -------
    np.ndarray
        Upper-triangular Cholesky factor of ``A``, same shape.
    """
    n = A.shape[0]
    n_blocks = patch_size ** 2
    nband = n // n_blocks

    A_chol = np.zeros_like(A)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        # np.linalg.cholesky returns the lower factor L; transpose to match
        # MATLAB's upper-factor convention.
        A_chol[sl, sl] = np.linalg.cholesky(A[sl, sl]).T
    return A_chol
