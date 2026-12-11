"""Gibbs sampler for GP-BPFA with single-precision working arrays.

This is a drop-in replacement for ``bpfa.bpfa_gp`` that applies three
optimisations:

1. **BLAS thread control** -- small per-atom LAPACK calls are much faster with
   a small thread pool than with a wide default pool.  ``blas_threads`` wraps
   the sweep in :func:`threadpoolctl.threadpool_limits`.
2. **No per-atom inverse** -- the posterior *precision* is factorised once with
   :func:`block_chol`; the posterior mean comes from triangular solves
   (:func:`block_chol_solve`) and the draw from
   :func:`block_chol_cov_factor`, instead of ``blockinv`` followed by ``chol``
   and two matvecs.
3. **float32 working arrays** -- ``A``, ``S`` and the maintained residual are
   single precision by default, halving memory traffic in the bandwidth-bound
   atom loops.

The model, priors, scan order and random-number call sequence are unchanged.
Draws are therefore statistically equivalent to the reference, but not
bit-identical: the reference applies ``chol(Sigma).T`` while this module applies
``U_precision^{-1}`` to the same standard-normal vector.  With
``dtype=np.float64, blas_threads=None`` the two samplers follow the same
Markov chain model and have the same stationary distribution.
"""

from __future__ import annotations

import contextlib
import time

import numpy as np
import scipy.sparse as sp

from .block_ops import (
    block_chol,
    block_chol_cov_factor,
    block_chol_solve,
    block_inv,
)


# ---------------------------------------------------------------------------
# Thread-pool helper
# ---------------------------------------------------------------------------

def _thread_limits(limits: int | None):
    """Return a context manager limiting BLAS/LAPACK threads, if possible."""
    if limits is None:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # pragma: no cover - optional dependency
        return contextlib.nullcontext()
    return threadpool_limits(limits=limits)


# ---------------------------------------------------------------------------
# Observation support
# ---------------------------------------------------------------------------

def _support_arrays(
    Index: sp.spmatrix,
    X: np.ndarray | sp.spmatrix,
    dtype: np.dtype,
) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Return the observation support and the data values on that support."""
    if not sp.issparse(Index):
        Index = sp.csc_matrix(np.asarray(Index, dtype=bool))
    else:
        Index = Index.tocsc(copy=True)
    Index.eliminate_zeros()
    Index.sort_indices()

    P, N = Index.shape
    rows = Index.indices.astype(np.int64, copy=False)
    counts = np.diff(Index.indptr)
    cols = np.repeat(np.arange(N, dtype=np.int64), counts)

    if sp.issparse(X):
        Xc = X.tocsc(copy=True)
        Xc.sort_indices()
        if (
            Xc.shape == Index.shape
            and np.array_equal(Xc.indptr, Index.indptr)
            and np.array_equal(Xc.indices, Index.indices)
        ):
            xvals = np.asarray(Xc.data, dtype=dtype).copy()
        else:
            xvals = np.asarray(Xc[rows, cols], dtype=dtype).ravel()
    else:
        xvals = np.asarray(X[rows, cols], dtype=dtype)

    return Index, rows, cols, xvals


# ---------------------------------------------------------------------------
# Sparse-support sampler
# ---------------------------------------------------------------------------

def _validate_collect_from(collect_from: int | None, n_iter: int) -> None:
    if collect_from is not None and not (1 <= int(collect_from) <= int(n_iter)):
        raise ValueError(
            f"collect_from must be in [1, n_iter={n_iter}], got {collect_from}."
        )


def _bpfa_gp_sparse(
    X: np.ndarray | sp.spmatrix,
    Index: sp.spmatrix,
    R: np.ndarray | None,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator,
    dtype: np.dtype,
    verbose: bool,
    fixed_A: np.ndarray | None = None,
    collect_from: int | None = None,
    use_gp: bool = False,
) -> tuple:
    """Memory-efficient Gibbs sampler operating only on observed entries."""
    typ = dtype.type
    _validate_collect_from(collect_from, n_iter)
    Index, rows, cols, xvals = _support_arrays(Index, X, dtype)
    P, N = Index.shape
    n_obs = int(Index.nnz)
    patch_mean_accum = (
        np.zeros((P, N), dtype=dtype) if collect_from is not None else None
    )
    n_collected = 0

    # -----------------------------------------------------------------
    # Hyper-parameters (identical to the reference implementation)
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
    # Initialisation (working precision follows ``dtype``)
    # -----------------------------------------------------------------
    if fixed_A is not None:
        A = np.asarray(fixed_A, dtype=dtype).copy()
        if A.shape != (P, K):
            raise ValueError(f"fixed_A must have shape {(P, K)}, got {A.shape}.")
    else:
        A = rng.standard_normal((P, K), dtype=dtype)
    S = rng.standard_normal((N, K), dtype=dtype)
    Z = np.zeros((N, K), dtype=bool)
    Pi = np.ones(K, dtype=dtype)
    alpha = typ(1.0)
    phi = typ(1.0)
    tao = np.ones(K, dtype=dtype)

    # R^{-1} is required once by the model; it is *not* recomputed per atom.
    n_blocks = patch_size ** 2
    nband = P // n_blocks
    if use_gp:
        RR = block_inv(np.asarray(R, dtype=dtype), patch_size)
        # Stacked per-spatial-position band blocks of R^{-1}, for the shared
        # GP-precision (tao) quadratic form sum_k A_k^T R^{-1} A_k.
        RR_blocks = np.stack([
            RR[s * nband:(s + 1) * nband, s * nband:(s + 1) * nband]
            for s in range(n_blocks)
        ])
    else:
        # Non-GP BPFA (Xing et al. eq. 5): d_k ~ N(0, P^{-1} I); R ignored.
        RR = np.eye(P, dtype=dtype)
        RR_blocks = None
    PRR = typ(P) * RR
    diag_idx = np.diag_indices(P)
    # exp() overflows above ~88 in float32 and ~709 in float64.
    log_clip = 80.0 if dtype.itemsize <= 4 else 700.0

    losses: list[float] = []
    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        # Residual restricted to the observed support.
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
                any_z = bool(z_j.any())

                if any_z:
                    res[zc] += Aj[rows[zc]] * Sj[cols[zc]]

                    w = Sj[cols[zc]]
                    diag_val = np.bincount(
                        rows[zc], weights=w * w, minlength=P
                    ).astype(dtype, copy=False)
                    mu_data = np.bincount(
                        rows[zc], weights=res[zc] * w, minlength=P
                    ).astype(dtype, copy=False)
                else:
                    diag_val = np.zeros(P, dtype=dtype)
                    mu_data = np.zeros(P, dtype=dtype)

                sig_A = PRR * tao[j]
                sig_A[diag_idx] += phi * diag_val

                # One Cholesky factor gives both the posterior mean (triangular
                # solves) and the sampling factor; no inverse is formed.
                U = block_chol(sig_A, patch_size)
                mu_A = phi * block_chol_solve(U, mu_data, patch_size)
                eps = rng.standard_normal(P, dtype=dtype)
                A[:, j] = block_chol_cov_factor(U, eps, patch_size) + mu_A

                if any_z:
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
            ).astype(dtype, copy=False)
            a_x = np.bincount(
                cols, weights=Aj[rows] * res, minlength=N
            ).astype(dtype, copy=False)

            log_ratio = -(
                S[:, j] ** 2 * a_sq_sum / typ(2.0) - S[:, j] * a_x
            ) * phi
            np.clip(log_ratio, -log_clip, log_clip, out=log_ratio)
            temp_z = np.exp(log_ratio) * Pi[j]

            p_one = temp_z / (temp_z + (typ(1.0) - Pi[j]))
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
                ).astype(dtype, copy=False)
                a_x = np.bincount(
                    cols[zc], weights=w * res[zc], minlength=N
                ).astype(dtype, copy=False)

                sig_s = typ(1.0) / (alpha + phi * a_sq[z_j])
                mu_s = phi * sig_s * a_x[z_j]
                S[z_j, j] = (
                    rng.standard_normal(int(z_j.sum()), dtype=dtype)
                    * np.sqrt(sig_s)
                    + mu_s
                )

                res[zc] -= Aj[rows[zc]] * Sj[cols[zc]]

            not_z_j = ~z_j
            if not_z_j.any():
                S[not_z_j, j] = (
                    rng.standard_normal(int(not_z_j.sum()), dtype=dtype)
                    * np.sqrt(typ(1.0) / alpha)
                )

        # -----------------------------------------------------------------
        # Sample Pi, phi, alpha  (hyper-parameters)
        # -----------------------------------------------------------------
        z_sum = Z.sum(axis=0)

        ai = a0 + z_sum
        bi = b0 + N - z_sum
        Pi = rng.beta(ai, bi).astype(dtype, copy=False)

        residual_sq = float(np.dot(res, res))
        ci = c0 + 0.5 * n_obs
        di = d0 + 0.5 * residual_sq
        phi = typ(rng.gamma(shape=ci, scale=1.0 / di))

        ei = e0 + 0.5 * K * N
        fi = f0 + 0.5 * float(np.dot(S.ravel(), S.ravel()))
        alpha = typ(rng.gamma(shape=ei, scale=1.0 / fi))

        # -----------------------------------------------------------------
        # Update shared tao  (single GP precision 1/zeta1, Xing et al. §3):
        # Gamma(a1 + PK/2, b1 + (P/2) * sum_k A_k^T R^{-1} A_k), broadcast
        # to all atoms (tao stays a (K,) array for API compatibility).
        # Skipped for non-GP BPFA, where tao = 1 (eq. 5 prior).
        # -----------------------------------------------------------------
        if use_gp:
            A_blocks = A.reshape(n_blocks, nband, K)
            quad_sum = float(np.sum(A_blocks * np.matmul(RR_blocks, A_blocks)))
            ai1 = a1 + 0.5 * P * K
            bi1 = b1 + 0.5 * quad_sum * P
            tao.fill(rng.gamma(shape=ai1, scale=1.0 / bi1))

        mse = residual_sq / max(n_obs, 1.0)
        losses.append(mse)
        if patch_mean_accum is not None and it >= collect_from:
            patch_mean_accum += A @ (Z * S).T
            n_collected += 1
        if verbose:
            elapsed = time.perf_counter() - t0
            print(f"iter: {it:4d}    time: {elapsed:.3f}s    mse: {mse:.6g}")

    if patch_mean_accum is not None:
        patch_mean = patch_mean_accum / max(n_collected, 1)
        return A, S, Z, tao, np.asarray(losses, dtype=float), patch_mean
    return A, S, Z, tao, np.asarray(losses, dtype=float)


# ---------------------------------------------------------------------------
# Dense reference sampler (same optimisations, dense residual)
# ---------------------------------------------------------------------------

def _bpfa_gp_dense(
    X: np.ndarray,
    Index: sp.spmatrix | np.ndarray,
    R: np.ndarray | None,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator,
    dtype: np.dtype,
    verbose: bool,
    fixed_A: np.ndarray | None = None,
    collect_from: int | None = None,
    use_gp: bool = False,
) -> tuple:
    """Dense Gibbs sampler with Cholesky solves and optional float32."""
    _validate_collect_from(collect_from, n_iter)
    typ = dtype.type
    P, N = X.shape
    patch_mean_accum = (
        np.zeros((P, N), dtype=dtype) if collect_from is not None else None
    )
    n_collected = 0

    a0 = 1.0
    b0 = N / 4.0
    c0 = 1e-5
    d0 = 1e-5
    e0 = 1e-5
    f0 = 1e-5
    a1 = 1e-5
    b1 = 1e-5

    if fixed_A is not None:
        A = np.asarray(fixed_A, dtype=dtype).copy()
        if A.shape != (P, K):
            raise ValueError(f"fixed_A must have shape {(P, K)}, got {A.shape}.")
    else:
        A = rng.standard_normal((P, K), dtype=dtype)
    S = rng.standard_normal((N, K), dtype=dtype)
    Z = np.zeros((N, K), dtype=bool)
    Pi = np.ones(K, dtype=dtype)
    alpha = typ(1.0)
    phi = typ(1.0)
    tao = np.ones(K, dtype=dtype)

    n_blocks = patch_size ** 2
    nband = P // n_blocks
    if use_gp:
        RR = block_inv(np.asarray(R, dtype=dtype), patch_size)
        # Stacked per-spatial-position band blocks of R^{-1}, for the shared
        # GP-precision (tao) quadratic form sum_k A_k^T R^{-1} A_k.
        RR_blocks = np.stack([
            RR[s * nband:(s + 1) * nband, s * nband:(s + 1) * nband]
            for s in range(n_blocks)
        ])
    else:
        # Non-GP BPFA (Xing et al. eq. 5): d_k ~ N(0, P^{-1} I); R ignored.
        RR = np.eye(P, dtype=dtype)
        RR_blocks = None
    PRR = typ(P) * RR
    diag_idx = np.diag_indices(P)
    log_clip = 80.0 if dtype.itemsize <= 4 else 700.0

    X = np.asarray(X, dtype=dtype)
    if sp.issparse(Index):
        Index_dense = np.asarray(Index.todense(), dtype=dtype)
    else:
        Index_dense = np.asarray(Index, dtype=dtype)

    losses: list[float] = []
    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        X_k = Index_dense * X - Index_dense * (A @ (Z * S).T)

        # -----------------------------------------------------------------
        # Sample A
        # -----------------------------------------------------------------
        if fixed_A is None:
            for j in range(K):
                z_j = Z[:, j]
                nz = int(z_j.sum())
                Aj = A[:, j]

                if nz:
                    Sj = S[z_j, j]
                    X_k[:, z_j] += Index_dense[:, z_j] * (Aj[:, None] * Sj[None, :])
                    s_sq = Sj ** 2
                    diag_val = phi * (
                        Index_dense[:, z_j] * s_sq[None, :]
                    ).sum(axis=1)
                    mu_data = X_k[:, z_j] @ Sj
                else:
                    diag_val = np.zeros(P, dtype=dtype)
                    mu_data = np.zeros(P, dtype=dtype)

                sig_A = PRR * tao[j]
                sig_A[diag_idx] += diag_val

                U = block_chol(sig_A, patch_size)
                mu_A = phi * block_chol_solve(U, mu_data, patch_size)
                eps = rng.standard_normal(P, dtype=dtype)
                A[:, j] = block_chol_cov_factor(U, eps, patch_size) + mu_A

                if nz:
                    Sj = S[z_j, j]
                    X_k[:, z_j] -= (
                        Index_dense[:, z_j] * (A[:, j][:, None] * Sj[None, :])
                    )

        # -----------------------------------------------------------------
        # Sample Z
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]
            Aj = A[:, j]

            if z_j.any():
                X_k[:, z_j] += (
                    Index_dense[:, z_j]
                    * (Aj[:, None] * S[z_j, j][None, :])
                )

            a_sq_sum = (Aj ** 2) @ Index_dense
            a_x = Aj @ X_k

            log_ratio = -(
                S[:, j] ** 2 * a_sq_sum / typ(2.0) - S[:, j] * a_x
            ) * phi
            np.clip(log_ratio, -log_clip, log_clip, out=log_ratio)
            temp_z = np.exp(log_ratio) * Pi[j]
            p_one = temp_z / (temp_z + (typ(1.0) - Pi[j]))
            Z[:, j] = rng.uniform(size=N) < p_one

            z_j_new = Z[:, j]
            if z_j_new.any():
                X_k[:, z_j_new] -= (
                    Index_dense[:, z_j_new]
                    * (Aj[:, None] * S[z_j_new, j][None, :])
                )

        # -----------------------------------------------------------------
        # Sample S
        # -----------------------------------------------------------------
        for j in range(K):
            z_j = Z[:, j]
            Aj = A[:, j]

            if z_j.any():
                X_k[:, z_j] += (
                    Index_dense[:, z_j]
                    * (Aj[:, None] * S[z_j, j][None, :])
                )

                a_sq_sum_obs = (Aj ** 2) @ Index_dense[:, z_j]
                a_x_obs = Aj @ X_k[:, z_j]

                sig_s = typ(1.0) / (alpha + phi * a_sq_sum_obs)
                mu_s = phi * sig_s * a_x_obs
                S[z_j, j] = (
                    rng.standard_normal(int(z_j.sum()), dtype=dtype)
                    * np.sqrt(sig_s)
                    + mu_s
                )

                X_k[:, z_j] -= (
                    Index_dense[:, z_j]
                    * (Aj[:, None] * S[z_j, j][None, :])
                )

            not_z_j = ~z_j
            if not_z_j.any():
                S[not_z_j, j] = (
                    rng.standard_normal(int(not_z_j.sum()), dtype=dtype)
                    * np.sqrt(typ(1.0) / alpha)
                )

        # -----------------------------------------------------------------
        # Hyper-parameters
        # -----------------------------------------------------------------
        z_sum = Z.sum(axis=0)
        Pi = rng.beta(a0 + z_sum, b0 + N - z_sum).astype(dtype, copy=False)

        n_obs = float(Index_dense.sum())
        residual = Index_dense * (X - A @ (Z * S).T)
        residual_sq = float(np.dot(residual.ravel(), residual.ravel()))
        ci = c0 + 0.5 * n_obs
        di = d0 + 0.5 * residual_sq
        phi = typ(rng.gamma(shape=ci, scale=1.0 / di))

        ei = e0 + 0.5 * K * N
        fi = f0 + 0.5 * float(np.dot(S.ravel(), S.ravel()))
        alpha = typ(rng.gamma(shape=ei, scale=1.0 / fi))

        # Shared tao (single GP precision 1/zeta1, Xing et al. §3):
        # Gamma(a1 + PK/2, b1 + (P/2) * sum_k A_k^T R^{-1} A_k), broadcast
        # to all atoms (tao stays a (K,) array for API compatibility).
        # Skipped for non-GP BPFA, where tao = 1 (eq. 5 prior).
        if use_gp:
            A_blocks = A.reshape(n_blocks, nband, K)
            quad_sum = float(np.sum(A_blocks * np.matmul(RR_blocks, A_blocks)))
            ai1 = a1 + 0.5 * P * K
            bi1 = b1 + 0.5 * quad_sum * P
            tao.fill(rng.gamma(shape=ai1, scale=1.0 / bi1))

        mse = residual_sq / max(n_obs, 1.0)
        losses.append(mse)
        if patch_mean_accum is not None and it >= collect_from:
            patch_mean_accum += A @ (Z * S).T
            n_collected += 1
        if verbose:
            elapsed = time.perf_counter() - t0
            print(f"iter: {it:4d}    time: {elapsed:.3f}s    mse: {mse:.6g}")

    if patch_mean_accum is not None:
        patch_mean = patch_mean_accum / max(n_collected, 1)
        return A, S, Z, tao, np.asarray(losses, dtype=float), patch_mean
    return A, S, Z, tao, np.asarray(losses, dtype=float)


# ---------------------------------------------------------------------------
# Public dispatcher
# ---------------------------------------------------------------------------

def bpfa_gp(
    X: np.ndarray | sp.spmatrix,
    Index: sp.spmatrix | np.ndarray,
    R: np.ndarray | None,
    K: int,
    patch_size: int,
    n_iter: int,
    rng: np.random.Generator | None = None,
    *,
    method: str | None = None,
    dtype: np.dtype | type = np.float32,
    blas_threads: int | None = 1,
    verbose: bool = False,
    fixed_A: np.ndarray | None = None,
    device: str = "cpu",
    collect_from: int | None = None,
    use_gp: bool = False,
) -> tuple:
    """Gibbs sampler for BPFA (fast implementation).

    Parameters
    ----------
    X, Index, R, K, patch_size, n_iter:
        Same meaning as :func:`bpfa.bpfa_gp`.
    rng:
        NumPy random generator.  The call sequence matches the reference
        implementation when ``dtype=np.float64``.
    method:
        ``"dense"``, ``"sparse"`` or ``None`` (auto).
    dtype:
        Working precision (``np.float32`` by default, ``np.float64`` for the
        original numerics).
    blas_threads:
        Thread limit applied to BLAS/LAPACK for the duration of the sweep.
        ``None`` leaves the environment default untouched. Ignored when
        ``device="gpu"``.
    verbose:
        Print per-iteration timing and MSE.
    device:
        ``"cpu"`` (default) uses the NumPy/SciPy sampler above.
        ``"gpu"`` uses the Intel XPU backend in
        :mod:`bpfa_fast.gpu_sampler` (sparse method, float32 only; requires
        PyTorch with XPU support). GPU trajectories are statistically
        equivalent to the CPU ones but not bitwise identical.
    collect_from:
        Optional 1-based iteration from which to average the patch-space
        reconstruction ``A @ (Z*S).T`` over Gibbs samples (posterior-mean
        estimate, as in Xing et al. 2012).  When given, a sixth return
        value ``patch_mean`` (shape ``(P, N)``) is appended; the default
        ``None`` preserves the legacy 5-tuple return.
    use_gp:
        If ``False`` (default), the non-GP BPFA of Xing et al. §2.3 is
        used, with the i.i.d. prior ``d_k ~ N(0, P^{-1} I)`` (eq. 5):
        ``R`` is ignored (may be ``None``) and ``tao`` stays 1.  If
        ``True``, dictionary atoms have the Gaussian-process spectral
        prior of §2.4 (``R`` is the GP covariance and the shared precision
        ``tao`` is sampled).

    Returns
    -------
    A, S, Z, tao, losses[, patch_mean]
        Same as :func:`bpfa.bpfa_gp`, plus ``patch_mean`` iff
        ``collect_from`` is given.
    """
    if rng is None:
        rng = np.random.default_rng()
    if use_gp and R is None:
        raise ValueError("R (GP covariance) is required when use_gp=True.")
    dtype = np.dtype(dtype)

    if device not in ("cpu", "gpu"):
        raise ValueError(f"device must be 'cpu' or 'gpu', got {device!r}.")
    if device == "gpu":
        if dtype != np.dtype(np.float32):
            raise ValueError(
                "device='gpu' requires dtype=np.float32 "
                f"(got {dtype}); use device='cpu' for float64."
            )
        if method == "dense":
            raise ValueError(
                "device='gpu' implements the sparse sampler only; "
                "use method='sparse' or device='cpu' for the dense path."
            )
        from .gpu_sampler import bpfa_gp_gpu

        return bpfa_gp_gpu(
            X, Index, R, K, patch_size, n_iter, rng=rng, verbose=verbose,
            fixed_A=fixed_A, collect_from=collect_from, use_gp=use_gp,
        )

    if method is None:
        if sp.issparse(Index):
            density = Index.nnz / max(1, Index.shape[0] * Index.shape[1])
            method = "sparse" if density <= 0.35 else "dense"
        else:
            method = "dense"

    with _thread_limits(blas_threads):
        if method == "sparse":
            if not sp.issparse(Index):
                Index = sp.csc_matrix(np.asarray(Index, dtype=bool))
            return _bpfa_gp_sparse(
                X, Index, R, K, patch_size, n_iter, rng, dtype, verbose,
                fixed_A=fixed_A, collect_from=collect_from, use_gp=use_gp,
            )
        if method == "dense":
            if sp.issparse(X):
                X = np.asarray(X.todense())
            return _bpfa_gp_dense(
                X, Index, R, K, patch_size, n_iter, rng, dtype, verbose,
                fixed_A=fixed_A, collect_from=collect_from, use_gp=use_gp,
            )

    raise ValueError(f"method must be 'dense' or 'sparse', got {method!r}.")
