"""
cov_matrix.py
-------------
Gaussian Process covariance matrix construction.

MATLAB original: CovMatrix.m
  by Zhengming Xing, Duke University
"""

import numpy as np


def cov_matrix(
    wavelength: np.ndarray,
    omega: float,
    patch_size: int,
    miss_index: np.ndarray,
    P: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the GP covariance matrix and its observed/missing sub-matrices.

    Constructs a squared-exponential (Ornstein–Uhlenbeck) kernel:

        R[i, j] = exp(-|lambda_i - lambda_j| / omega)

    The kernel is tiled to cover all ``patch_size**2`` spatial positions of a
    patch, giving a block-diagonal structure where every block shares the same
    ``(nband, nband)`` kernel matrix.  Indices follow the spatial-major,
    band-fastest layout of ``vectorize_patch``: entry ``s * nband + b`` for
    spatial position ``s`` and band ``b``.

    Parameters
    ----------
    wavelength:
        1-D array of wavelength values (or band indices), length ``nband``.
    omega:
        Kernel length-scale (GP bandwidth).
    patch_size:
        Spatial patch side length.  The full covariance covers
        ``nband * patch_size**2`` rows/columns.
    miss_index:
        Boolean array of length ``nband * patch_size**2``.  ``True`` marks
        entries that belong to *missing* bands.
    P:
        Unused; kept for API compatibility with the original MATLAB signature.

    Returns
    -------
    R:
        Covariance sub-matrix for *observed* bands, shape
        ``(n_obs, n_obs)``.
    Ron:
        Cross-covariance between missing and observed bands, shape
        ``(n_miss, n_obs)``.
    Rn:
        Covariance sub-matrix for *missing* bands, shape
        ``(n_miss, n_miss)``.
    """
    wavelength = np.asarray(wavelength, dtype=float)
    nband = len(wavelength)

    # Pairwise absolute differences
    dis = np.abs(wavelength[:, None] - wavelength[None, :])  # (nband, nband)

    # Ornstein–Uhlenbeck (exponential) kernel
    temp_R = np.exp(-dis / omega)

    # Build block-diagonal covariance tiled over patch_size**2 pixel positions
    n_blocks = patch_size ** 2
    full_size = nband * n_blocks
    RR = np.zeros((full_size, full_size))
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        RR[sl, sl] = temp_R

    miss_index = np.asarray(miss_index, dtype=bool)
    obs_index = ~miss_index

    R = RR[np.ix_(obs_index, obs_index)]   # observed × observed
    Ron = RR[np.ix_(miss_index, obs_index)]  # missing  × observed
    Rn = RR[np.ix_(miss_index, miss_index)]  # missing  × missing

    return R, Ron, Rn
