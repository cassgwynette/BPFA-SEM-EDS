"""
sparse_mult.py
--------------
Sparse outer-product accumulation for the Gibbs sampler.

MATLAB original: sparse_mult.m
  by Mingyuan Zhou, Duke ECE (mz1@ee.duke.edu)
"""

import numpy as np
import scipy.sparse as sp


def sparse_mult(
    Y_flag: sp.spmatrix | np.ndarray,
    D: np.ndarray,
    S: np.ndarray,
) -> np.ndarray:
    """Compute ``(D * S.T) * Y_flag`` exploiting sparsity of ``Y_flag``.

    The original MATLAB computes this as a sum of rank-1 sparse outer
    products to avoid dense intermediates.  This version falls back to a
    dense-but-fast equivalent when ``Y_flag`` is not sparse, and uses an
    efficient vectorised form when it is.

    The result is equivalent to ``(D[:, None] * S[None, :]) * Y_flag``
    summed over the column dimension of D (here D and S are always 1-D in
    the BPFA_GP loop).

    Parameters
    ----------
    Y_flag:
        Boolean/float indicator matrix of shape ``(P, N)``.  Can be a
        ``scipy.sparse`` matrix or a dense ``np.ndarray``.
    D:
        Dictionary atom, shape ``(P,)`` or ``(P, 1)``.
    S:
        Coefficient vector, shape ``(N,)`` or ``(N, 1)``.

    Returns
    -------
    np.ndarray
        Dense matrix of shape ``(P, N)`` equal to
        ``diag(D) @ Y_flag @ diag(S)``.

    Notes
    -----
    In the BPFA Gibbs sampler ``D`` and ``S`` are always 1-D vectors
    (a single dictionary column and its coefficient column).  The function
    matches the MATLAB loop-based formulation exactly.
    """
    D = np.asarray(D).ravel()
    S = np.asarray(S).ravel()

    if sp.issparse(Y_flag):
        # Efficient sparse path: diag(D) @ Y_flag @ diag(S)
        # Using sparse diagonal scaling avoids materialising a dense matrix.
        P = len(D)
        N = len(S)
        result = sp.diags(D) @ Y_flag @ sp.diags(S)
        return np.asarray(result.todense())
    else:
        # Dense fallback
        return D[:, None] * Y_flag * S[None, :]
