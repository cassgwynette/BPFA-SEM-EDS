"""
gp_predict.py
-------------
Predict dictionary atoms for missing spectral bands using the GP posterior.

MATLAB original: GP_Predict.m
  by Zhengming Xing, Duke University
"""

import numpy as np

from .block_ops import blockinv


def gp_predict(
    A: np.ndarray,
    R: np.ndarray,
    Ron: np.ndarray,
    Rn: np.ndarray,
    tao: np.ndarray,
    patch_size: int,
    K: int,
) -> np.ndarray:
    """Predict dictionary atoms for missing bands via GP posterior mean.

    Uses the standard conditional Gaussian formula:

        A_missing | A_observed ~ N( Ron * R^{-1} * A_observed,
                                    tao_j * (Rn - Ron * R^{-1} * Ron^T) )

    Only the **mean** is returned (matching the MATLAB implementation).

    Parameters
    ----------
    A:
        Dictionary matrix for *observed* bands, shape ``(P_obs, K)``
        where ``P_obs = n_obs_bands * patch_size**2``.
    R:
        GP covariance for observed bands, shape ``(P_obs, P_obs)``.
    Ron:
        GP cross-covariance (missing × observed), shape
        ``(P_miss, P_obs)``.
    Rn:
        GP covariance for missing bands, shape ``(P_miss, P_miss)``.
    tao:
        Dictionary precision vector, shape ``(K,)``.
    patch_size:
        Spatial patch side length; used for block-structured inversion of
        ``R``.
    K:
        Dictionary size.

    Returns
    -------
    A_pre:
        Predicted dictionary atoms for missing bands, shape
        ``(P_miss, K)``.

    Notes
    -----
    ``A_pre_v`` (the posterior variance per atom) is computed but not used
    to draw a sample, mirroring the commented-out sampling line in the
    original MATLAB code.
    """
    RR = blockinv(R, patch_size)         # (P_obs, P_obs)
    Ron_RR = Ron @ RR                    # (P_miss, P_obs)

    P_miss = Ron.shape[0]
    A_pre = np.zeros((P_miss, K))

    for j in range(K):
        A_pre[:, j] = Ron_RR @ A[:, j]
        # Posterior variance (unused — posterior mean only, matching MATLAB):
        # A_pre_v = tao[j] * (Rn - Ron_RR @ Ron.T)

    return A_pre
