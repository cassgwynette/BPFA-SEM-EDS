"""
bpfa_gp.py
----------
Gibbs sampler for the Gaussian Process Beta Process Factor Analysis model.

MATLAB original: BPFA_GP.m
  by Zhengming Xing, Duke University
"""

import time
import numpy as np
import scipy.sparse as sp

from .block_ops import blockinv, blockchol
from .sparse_mult import sparse_mult


def bpfa_gp(
    X: np.ndarray,
    Index: sp.spmatrix | np.ndarray,
    R: np.ndarray,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gibbs sampler for GP-BPFA.

    Implements the full blocked Gibbs sampling scheme for the Beta Process
    Factor Analysis model with Gaussian Process spectral prior on the
    dictionary atoms.

    Parameters
    ----------
    X:
        Observed data matrix, shape ``(P, N)``.  Each column is a vectorised
        patch; ``P = n_band * patch_size**2``.
    Index:
        Binary observation indicator, same shape as ``X``.  ``True`` / ``1``
        marks entries that were actually sampled.  May be sparse or dense.
    R:
        GP prior covariance for *observed* bands, shape ``(P, P)``.
    K:
        Dictionary size (number of atoms / factors).
    patch_size:
        Spatial patch side length; used for block-structured inversions.
    n_iter:
        Number of Gibbs sampling iterations.
    rng:
        Optional NumPy random generator.  Pass a seeded generator for
        reproducibility, e.g. ``np.random.default_rng(0)``.

    Returns
    -------
    A:
        Dictionary matrix, shape ``(P, K)``.
    S:
        Coefficient matrix, shape ``(N, K)``.
    Z:
        Binary usage indicator, shape ``(N, K)``, dtype ``bool``.
    tao:
        Dictionary precision vector, shape ``(K,)``.

    Notes
    -----
    Hyper-parameter conventions
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    * ``(a0, b0)`` — Beta prior on ``Pi`` (atom inclusion probability).
      ``b0 = N/4`` favours sparse usage, matching the original code.
    * ``(c0, d0)`` — Gamma prior on ``phi`` (noise precision).
    * ``(e0, f0)`` — Gamma prior on ``alpha`` (coefficient precision).
    * ``(a1, b1)`` — Gamma prior on ``tao_j`` (dictionary precision).

    All priors use small values (``1e-5``) except ``b0``, matching the
    MATLAB defaults.

    Random sampling correspondence
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    * ``np.random.default_rng().beta(a, b)``  ↔  ``betarnd(a, b)``
    * ``np.random.default_rng().gamma(shape, scale=1/rate)``  ↔
      ``gamrnd(shape, 1/rate)``
    """
    if rng is None:
        rng = np.random.default_rng()

    P, N = X.shape

    # -----------------------------------------------------------------
    # Hyper-parameters
    # -----------------------------------------------------------------
    a0 = 1.0
    b0 = N / 4.0
    c0 = 1e-5
    d0 = 1e-5
    e0 = 1e-5
    f0 = 1e-5
    a1 = 1e-5
    b1 = 1e-5

    # -----------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------
    A = rng.standard_normal((P, K))          # (P, K)  dictionary
    S = rng.standard_normal((N, K))          # (N, K)  coefficients
    Z = np.zeros((N, K), dtype=bool)         # (N, K)  usage indicators
    Pi = np.ones(K)                          # (K,)    inclusion probs
    alpha = 1.0                              # coefficient precision
    phi = 1.0                               # noise precision
    tao = np.ones(K)                         # (K,)    dictionary precisions

    # Precompute block-inverse of R once (reused every iteration)
    RR = blockinv(R, patch_size)             # (P, P)

    # Dense index for element-wise operations
    if sp.issparse(Index):
        Index_dense = np.asarray(Index.todense(), dtype=float)
    else:
        Index_dense = np.asarray(Index, dtype=float)

    # -----------------------------------------------------------------
    # Gibbs sampling loop
    # -----------------------------------------------------------------
    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        # Residual: X_k = Index .* X - Index .* A*(Z.*S)'
        # Only observed entries count; we maintain this throughout.
        X_k = Index_dense * X - Index_dense * (A @ (Z * S).T)

        # -----------------------------------------------------------------
        # Sample A  (dictionary atoms)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]  # boolean vector, length N
            nz = z_j.sum()

            if nz:
                # Add back contribution of atom j to X_k
                X_k[:, z_j] += sparse_mult(Index_dense[:, z_j], A[:, j], S[z_j, j])

                # Posterior covariance of A_j (block-structured)
                # sig_A = P * RR * tao_j + diag( phi * Index[:,z_j] @ S[z_j,j]^2 )
                s_sq = S[z_j, j] ** 2  # (nz,)
                diag_val = phi * (Index_dense[:, z_j] * s_sq[None, :]).sum(axis=1)  # (P,)
                mu_data = X_k[:, z_j] @ S[z_j, j]
            else:
                # No patch uses this atom: sample from the prior
                diag_val = np.zeros(P)
                mu_data = np.zeros(P)

            sig_A = P * RR * tao[j] + np.diag(diag_val)
            sig_A = blockinv(sig_A, patch_size)

            # Posterior mean
            mu_A = phi * sig_A @ mu_data

            # Sample via Cholesky: A_j ~ N(mu_A, sig_A)
            # blockchol returns upper factor U; U.T @ eps + mu gives the sample
            U = blockchol(sig_A, patch_size)
            A[:, j] = U.T @ rng.standard_normal(P) + mu_A

            if nz:
                # Remove new contribution from X_k
                X_k[:, z_j] -= sparse_mult(Index_dense[:, z_j], A[:, j], S[z_j, j])

        # -----------------------------------------------------------------
        # Sample Z  (binary usage indicators)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]

            # Add back contribution of atom j
            if z_j.any():
                X_k[:, z_j] += sparse_mult(Index_dense[:, z_j], A[:, j], S[z_j, j])

            # Log-likelihood ratio terms (vectorised over all N patches)
            a_sq_sum = (A[:, j] ** 2) @ Index_dense          # (N,)  = A_j^2' * Index
            a_x = A[:, j] @ X_k                              # (N,)  = A_j' * X_k

            # log p(z=1) + prior term, then exponentiate.
            # Clip to avoid overflow (MATLAB silently produces Inf; we cap it).
            log_ratio = -(S[:, j] ** 2 * a_sq_sum / 2.0 - S[:, j] * a_x) * phi
            log_ratio = np.clip(log_ratio, -700.0, 700.0)
            temp_z = np.exp(log_ratio) * Pi[j]

            # Bernoulli probability: p(z_jn = 1)
            p_one = temp_z / (temp_z + (1.0 - Pi[j]))
            Z[:, j] = rng.uniform(size=N) < p_one

            z_j_new = Z[:, j]
            if z_j_new.any():
                X_k[:, z_j_new] -= sparse_mult(Index_dense[:, z_j_new], A[:, j], S[z_j_new, j])

        # -----------------------------------------------------------------
        # Sample S  (latent coefficients)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]

            if z_j.any():
                X_k[:, z_j] += sparse_mult(Index_dense[:, z_j], A[:, j], S[z_j, j])

                # Posterior variance and mean for observed entries
                a_sq_sum_obs = (A[:, j] ** 2) @ Index_dense[:, z_j]  # (nz,)
                a_x_obs = A[:, j] @ X_k[:, z_j]                       # (nz,)

                sig_s = 1.0 / (alpha + phi * a_sq_sum_obs)   # (nz,)
                mu_s = phi * sig_s * a_x_obs                  # (nz,)
                S[z_j, j] = rng.standard_normal(z_j.sum()) * np.sqrt(sig_s) + mu_s

                X_k[:, z_j] -= sparse_mult(Index_dense[:, z_j], A[:, j], S[z_j, j])

            # Unused entries drawn from prior
            not_z_j = ~z_j
            if not_z_j.any():
                S[not_z_j, j] = rng.standard_normal(not_z_j.sum()) * np.sqrt(1.0 / alpha)

        # -----------------------------------------------------------------
        # Sample Pi, phi, alpha  (hyper-parameters)
        # -----------------------------------------------------------------
        z_sum = Z.sum(axis=0)  # (K,)

        # Pi_j ~ Beta(a0 + sum(Z_j), b0 + N - sum(Z_j))
        ai = a0 + z_sum
        bi = b0 + N - z_sum
        Pi = rng.beta(ai, bi)

        # phi ~ Gamma(c0 + 0.5*n_obs, 1 / (d0 + 0.5*||residual||^2))
        n_obs = Index_dense.sum()
        residual_sq = ((Index_dense * (X - A @ (Z * S).T)) ** 2).sum()
        ci = c0 + 0.5 * n_obs
        di = d0 + 0.5 * residual_sq
        phi = rng.gamma(shape=ci, scale=1.0 / di)

        # alpha ~ Gamma(e0 + K*N/2, 1 / (f0 + 0.5*||S||^2))
        ei = e0 + 0.5 * K * N
        fi = f0 + 0.5 * (S ** 2).sum()
        alpha = rng.gamma(shape=ei, scale=1.0 / fi)

        # -----------------------------------------------------------------
        # Update tao_j  (dictionary precision per atom)
        # -----------------------------------------------------------------
        ai1 = a1 + P / 2.0
        for j in range(K):
            bi1 = b1 + 0.5 * (A[:, j] @ RR @ A[:, j]) * P
            tao[j] = rng.gamma(shape=ai1, scale=1.0 / bi1)

        elapsed = time.perf_counter() - t0
        print(f"iter: {it:4d}    time: {elapsed:.3f}s")

    return A, S, Z, tao
