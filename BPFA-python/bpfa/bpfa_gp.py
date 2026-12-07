"""
bpfa_gp.py
----------
Gibbs sampler for the Gaussian Process Beta Process Factor Analysis model.

MATLAB original: BPFA_GP.m
  by Zhengming Xing, Duke University

This module contains two implementations of the sampler:

``_bpfa_gp_dense``
    The original dense implementation.  It materialises the full
    ``(P, N)`` residual matrix and is retained as the reference
    implementation (and for small fully-observed problems).

``_bpfa_gp_sparse``
    A memory-efficient implementation that only ever stores the residual on
    the observed support of ``Index``.  It is mathematically equivalent to
    the dense sampler for sparse observation masks, but its memory use scales
    with ``nnz(Index)`` instead of ``P * N``.

The public :func:`bpfa_gp` dispatches between them (or honours an explicit
``method=`` choice, which is useful for equivalence tests).
"""

import time
import numpy as np
import scipy.sparse as sp

from .block_ops import blockinv, blockchol


# ---------------------------------------------------------------------------
# Dense reference implementation
# ---------------------------------------------------------------------------

def _bpfa_gp_dense(
    X: np.ndarray,
    Index: sp.spmatrix | np.ndarray,
    R: np.ndarray,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator | None = None,
    *,
    fixed_A: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Original dense Gibbs sampler (reference implementation)."""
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
    if fixed_A is not None:
        A = np.asarray(fixed_A, dtype=float).copy()
        if A.shape != (P, K):
            raise ValueError(f"fixed_A must have shape {(P, K)}, got {A.shape}.")
    else:
        A = rng.standard_normal((P, K))      # (P, K)  dictionary
    S = rng.standard_normal((N, K))          # (N, K)  coefficients
    Z = np.zeros((N, K), dtype=bool)         # (N, K)  usage indicators
    Pi = np.ones(K)                          # (K,)    inclusion probs
    alpha = 1.0                              # coefficient precision
    phi = 1.0                                # noise precision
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
    losses: list[float] = []
    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        # Residual: X_k = Index .* X - Index .* A*(Z.*S)'
        # Only observed entries count; we maintain this throughout.
        X_k = Index_dense * X - Index_dense * (A @ (Z * S).T)

        # -----------------------------------------------------------------
        # Sample A  (dictionary atoms)
        # -----------------------------------------------------------------
        if fixed_A is None:
            for j in range(K):
                z_j = Z[:, j]  # boolean vector, length N
                nz = z_j.sum()

                if nz:
                    # Add back contribution of atom j to X_k
                    X_k[:, z_j] += _sparse_rank1(Index_dense[:, z_j], A[:, j], S[z_j, j])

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
                    X_k[:, z_j] -= _sparse_rank1(Index_dense[:, z_j], A[:, j], S[z_j, j])

        # -----------------------------------------------------------------
        # Sample Z  (binary usage indicators)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]

            # Add back contribution of atom j
            if z_j.any():
                X_k[:, z_j] += _sparse_rank1(Index_dense[:, z_j], A[:, j], S[z_j, j])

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
                X_k[:, z_j_new] -= _sparse_rank1(Index_dense[:, z_j_new], A[:, j], S[z_j_new, j])

        # -----------------------------------------------------------------
        # Sample S  (latent coefficients)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]

            if z_j.any():
                X_k[:, z_j] += _sparse_rank1(Index_dense[:, z_j], A[:, j], S[z_j, j])

                # Posterior variance and mean for observed entries
                a_sq_sum_obs = (A[:, j] ** 2) @ Index_dense[:, z_j]  # (nz,)
                a_x_obs = A[:, j] @ X_k[:, z_j]                       # (nz,)

                sig_s = 1.0 / (alpha + phi * a_sq_sum_obs)   # (nz,)
                mu_s = phi * sig_s * a_x_obs                  # (nz,)
                S[z_j, j] = rng.standard_normal(z_j.sum()) * np.sqrt(sig_s) + mu_s

                X_k[:, z_j] -= _sparse_rank1(Index_dense[:, z_j], A[:, j], S[z_j, j])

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
        # Reconstruction MSE on observed entries (loss proxy)
        residual = Index_dense * (X - A @ (Z * S).T)
        mse = float((residual ** 2).sum() / max(Index_dense.sum(), 1.0))
        losses.append(mse)
        print(f"iter: {it:4d}    time: {elapsed:.3f}s    mse: {mse:.6g}")

    return A, S, Z, tao, np.asarray(losses, dtype=float)


def _sparse_rank1(
    Y_flag: np.ndarray, D: np.ndarray, S: np.ndarray | float
) -> np.ndarray:
    """Dense ``diag(D) @ Y_flag @ diag(S)`` without a temporary copy.

    This is the same operation as :func:`bpfa.sparse_mult.sparse_mult` for the
    case used inside the Gibbs loop, where ``Y_flag`` is dense and ``S`` is
    either a vector of coefficients or a scalar.
    """
    D = np.asarray(D).ravel()
    return D[:, None] * Y_flag * S


# ---------------------------------------------------------------------------
# Sparse-support reference helpers
# ---------------------------------------------------------------------------

def _support_arrays(
    Index: sp.spmatrix,
    X: np.ndarray | sp.spmatrix,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Return the observation support and the data values on that support.

    Parameters
    ----------
    Index:
        Sparse observation mask of shape ``(P, N)``.
    X:
        Dense or sparse data matrix of the same shape.

    Returns
    -------
    Index_csc:
        ``Index`` as a CSC matrix with sorted indices.
    rows, cols:
        Row/column coordinate of every non-zero mask entry (length ``nnz``).
    xvals:
        Value of ``X`` at those coordinates, as ``float64``.
    """
    if not sp.issparse(Index):
        Index = sp.csc_matrix(np.asarray(Index, dtype=bool))
    else:
        Index = Index.tocsc(copy=True)
    # Drop any explicitly stored False entries so that ``nnz`` is exactly the
    # number of observed entries.
    Index.eliminate_zeros()
    Index.sort_indices()

    P, N = Index.shape
    rows = Index.indices.astype(np.int64, copy=False)
    counts = np.diff(Index.indptr)
    cols = np.repeat(np.arange(N, dtype=np.int64), counts)

    if sp.issparse(X):
        Xc = X.tocsc(copy=True)
        Xc.sort_indices()
        # Fast path: X and Index share the same sparsity structure.
        if (
            Xc.shape == Index.shape
            and np.array_equal(Xc.indptr, Index.indptr)
            and np.array_equal(Xc.indices, Index.indices)
        ):
            xvals = np.asarray(Xc.data, dtype=np.float64).copy()
        else:
            xvals = np.asarray(Xc[rows, cols], dtype=np.float64).ravel()
    else:
        xvals = np.asarray(X[rows, cols], dtype=np.float64)

    return Index, rows, cols, xvals


def _bpfa_gp_sparse(
    X: np.ndarray | sp.spmatrix,
    Index: sp.spmatrix,
    R: np.ndarray,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator | None = None,
    *,
    fixed_A: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Memory-efficient Gibbs sampler operating only on observed entries."""
    if rng is None:
        rng = np.random.default_rng()

    Index, rows, cols, xvals = _support_arrays(Index, X)
    P, N = Index.shape
    n_obs = int(Index.nnz)

    # -----------------------------------------------------------------
    # Hyper-parameters (identical to the dense implementation)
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
    if fixed_A is not None:
        A = np.asarray(fixed_A, dtype=float).copy()
        if A.shape != (P, K):
            raise ValueError(f"fixed_A must have shape {(P, K)}, got {A.shape}.")
    else:
        A = rng.standard_normal((P, K))
    S = rng.standard_normal((N, K))
    Z = np.zeros((N, K), dtype=bool)
    Pi = np.ones(K)
    alpha = 1.0
    phi = 1.0
    tao = np.ones(K)

    RR = blockinv(R, patch_size)

    losses: list[float] = []
    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        # Residual restricted to the observed support:
        #   res = X - A (Z*S)'   at the coordinates in (rows, cols).
        res = xvals.copy()
        for k in range(K):
            z_k = Z[:, k]
            res -= A[rows, k] * (z_k[cols] * S[cols, k])

        # -----------------------------------------------------------------
        # Sample A  (dictionary atoms)
        # -----------------------------------------------------------------
        if fixed_A is None:
            for j in range(K):
                z_j = Z[:, j]
                zc = z_j[cols]
                Aj = A[:, j]
                Sj = S[:, j]

                if z_j.any():
                    # Add back contribution of atom j to the residual.
                    res[zc] += Aj[rows[zc]] * Sj[cols[zc]]

                    w = Sj[cols[zc]]
                    diag_val = phi * np.bincount(
                        rows[zc], weights=w * w, minlength=P
                    )
                    mu_data = np.bincount(
                        rows[zc], weights=res[zc] * w, minlength=P
                    )
                else:
                    diag_val = np.zeros(P)
                    mu_data = np.zeros(P)

                sig_A = P * RR * tao[j] + np.diag(diag_val)
                sig_A = blockinv(sig_A, patch_size)

                mu_A = phi * sig_A @ mu_data
                U = blockchol(sig_A, patch_size)
                A[:, j] = U.T @ rng.standard_normal(P) + mu_A

                if z_j.any():
                    res[zc] -= Aj[rows[zc]] * Sj[cols[zc]]

        # -----------------------------------------------------------------
        # Sample Z  (binary usage indicators)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]
            zc = z_j[cols]
            Aj = A[:, j]
            Sj = S[:, j]

            if z_j.any():
                res[zc] += Aj[rows[zc]] * Sj[cols[zc]]

            a_sq_sum = np.bincount(
                cols, weights=Aj[rows] ** 2, minlength=N
            )
            a_x = np.bincount(
                cols, weights=Aj[rows] * res, minlength=N
            )

            log_ratio = -(S[:, j] ** 2 * a_sq_sum / 2.0 - S[:, j] * a_x) * phi
            log_ratio = np.clip(log_ratio, -700.0, 700.0)
            temp_z = np.exp(log_ratio) * Pi[j]

            p_one = temp_z / (temp_z + (1.0 - Pi[j]))
            Z[:, j] = rng.uniform(size=N) < p_one

            zc_new = Z[:, j][cols]
            res[zc_new] -= Aj[rows[zc_new]] * Sj[cols[zc_new]]

        # -----------------------------------------------------------------
        # Sample S  (latent coefficients)
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]
            zc = z_j[cols]
            Aj = A[:, j]
            Sj = S[:, j]

            if z_j.any():
                res[zc] += Aj[rows[zc]] * Sj[cols[zc]]

                w = Aj[rows[zc]]
                a_sq = np.bincount(
                    cols[zc], weights=w * w, minlength=N
                )
                a_x = np.bincount(
                    cols[zc], weights=w * res[zc], minlength=N
                )

                sig_s = 1.0 / (alpha + phi * a_sq[z_j])
                mu_s = phi * sig_s * a_x[z_j]
                S[z_j, j] = (
                    rng.standard_normal(int(z_j.sum())) * np.sqrt(sig_s)
                    + mu_s
                )

                res[zc] -= Aj[rows[zc]] * Sj[cols[zc]]

            not_z_j = ~z_j
            if not_z_j.any():
                S[not_z_j, j] = (
                    rng.standard_normal(int(not_z_j.sum()))
                    * np.sqrt(1.0 / alpha)
                )

        # -----------------------------------------------------------------
        # Sample Pi, phi, alpha  (hyper-parameters)
        # -----------------------------------------------------------------
        z_sum = Z.sum(axis=0)

        ai = a0 + z_sum
        bi = b0 + N - z_sum
        Pi = rng.beta(ai, bi)

        # The maintained residual is exactly Index .* (X - A (Z*S)') on the
        # support, so its squared norm is the quantity the dense code computes
        # by materialising the full residual matrix.
        residual_sq = float(res @ res)
        ci = c0 + 0.5 * n_obs
        di = d0 + 0.5 * residual_sq
        phi = rng.gamma(shape=ci, scale=1.0 / di)

        ei = e0 + 0.5 * K * N
        fi = f0 + 0.5 * float((S ** 2).sum())
        alpha = rng.gamma(shape=ei, scale=1.0 / fi)

        # -----------------------------------------------------------------
        # Update tao_j  (dictionary precision per atom)
        # -----------------------------------------------------------------
        ai1 = a1 + P / 2.0
        for j in range(K):
            bi1 = b1 + 0.5 * float(A[:, j] @ RR @ A[:, j]) * P
            tao[j] = rng.gamma(shape=ai1, scale=1.0 / bi1)

        elapsed = time.perf_counter() - t0
        mse = residual_sq / max(n_obs, 1.0)
        losses.append(mse)
        print(f"iter: {it:4d}    time: {elapsed:.3f}s    mse: {mse:.6g}")

    return A, S, Z, tao, np.asarray(losses, dtype=float)


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------

def bpfa_gp(
    X: np.ndarray | sp.spmatrix,
    Index: sp.spmatrix | np.ndarray,
    R: np.ndarray,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator | None = None,
    *,
    method: str | None = None,
    fixed_A: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gibbs sampler for GP-BPFA.

    Implements the full blocked Gibbs sampling scheme for the Beta Process
    Factor Analysis model with Gaussian Process spectral prior on the
    dictionary atoms.

    Parameters
    ----------
    X:
        Observed data matrix, shape ``(P, N)``.  Each column is a vectorised
        patch; ``P = n_band * patch_size**2``.  May be dense or sparse.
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
    method:
        ``"dense"`` or ``"sparse"``.  If omitted, the sparse implementation
        is used when ``Index`` is sparse and its density is at most 35 %;
        otherwise the dense implementation is used.  The explicit option is
        primarily useful for equivalence tests.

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
    losses:
        Observed-entry reconstruction MSE per iteration, shape ``(n_iter,)``.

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
    if method is None:
        if sp.issparse(Index):
            density = Index.nnz / max(1, Index.shape[0] * Index.shape[1])
            method = "sparse" if density <= 0.35 else "dense"
        else:
            method = "dense"

    if method == "sparse":
        if not sp.issparse(Index):
            Index = sp.csc_matrix(np.asarray(Index, dtype=bool))
        return _bpfa_gp_sparse(X, Index, R, K, patch_size, n_iter, rng=rng, fixed_A=fixed_A)

    if method == "dense":
        if sp.issparse(X):
            X = np.asarray(X.todense())
        return _bpfa_gp_dense(X, Index, R, K, patch_size, n_iter, rng=rng, fixed_A=fixed_A)

    raise ValueError(f"method must be 'dense' or 'sparse', got {method!r}.")
