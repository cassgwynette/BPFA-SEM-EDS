"""GPU (Intel XPU / Arc) backend for the BPFA sparse Gibbs sampler.

This module is the optional ``device="gpu"`` backend of
:mod:`bpfa_fast.bpfa_gp`, targeting Intel Arc GPUs via PyTorch XPU.  It is
loaded lazily (``torch`` is imported inside the function), so the CPU package
works unchanged when PyTorch/XPU is unavailable.

Equivalence note: given identical inputs, the batched Cholesky posterior
mean/draw agree with the CPU block operations to float32 rounding
(~1e-7 relative).  End-to-end trajectories are *statistically* equivalent to
the CPU sampler but not bitwise identical: the RNG streams differ (NumPy vs
Torch), and ``index_add`` scatter ordering on the device is not deterministic
at the last-bit level.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

_INSTALL_HINT = (
    "device='gpu' requires PyTorch with XPU support. Install it in a "
    "dedicated environment, e.g.:\n"
    "  uv pip install 'torch==2.9.1+xpu' --index-url "
    "https://download.pytorch.org/whl/xpu \\\n"
    "      --extra-index-url https://pypi.org/simple \\\n"
    "      --index-strategy unsafe-best-match\n"
    "See the GPU section of the repository README."
)


def _support(X, Index, dtype):
    """Observed support (rows, cols, values) as NumPy arrays, CSC order."""
    if not sp.issparse(Index):
        Index = sp.csc_matrix(np.asarray(Index, dtype=bool))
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
    return rows, cols, np.ascontiguousarray(xvals, dtype=dtype), P, N


def _rr_blocks(R, patch_size, dtype):
    """Block-diagonal inverse of R as (n_blocks, nband, nband) array."""
    n_blocks = patch_size**2
    P = R.shape[0]
    nband = P // n_blocks
    out = np.empty((n_blocks, nband, nband), dtype=dtype)
    for i in range(n_blocks):
        sl = slice(i * nband, (i + 1) * nband)
        out[i] = np.linalg.inv(np.asarray(R[sl, sl], dtype=np.float64)).astype(dtype)
    return out


def bpfa_gp_gpu(
    X,
    Index,
    R,
    K,
    patch_size,
    n_iter,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    verbose: bool = False,
    fixed_A: np.ndarray | None = None,
    collect_from: int | None = None,
    use_gp: bool = False,
):
    """Sparse BPFA Gibbs sampler on an Intel XPU device.

    Parameters mirror the sparse path of :func:`bpfa_fast.bpfa_gp`.
    ``seed`` (or a seed drawn from ``rng``) drives both the Torch device RNG
    and the NumPy hyper-parameter RNG.  float32 only.  If ``fixed_A`` of shape
    ``(P, K)`` is given, the dictionary is held fixed and only the codes
    (``Z``, ``S``) and hyper-parameters are sampled.  ``use_gp=False``
    (the default) selects the non-GP BPFA prior ``d_k ~ N(0, P^{-1} I)``
    (Xing et al. eq. 5): ``R`` is ignored (may be ``None``) and ``tao``
    stays 1.

    Returns ``(A, S, Z, tao, losses)`` as NumPy arrays in the original
    ``(P, K)`` / ``(N, K)`` layout, plus a posterior-mean patch matrix
    ``patch_mean`` iff ``collect_from`` (1-based) is given.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    if not torch.xpu.is_available():
        raise RuntimeError(
            "device='gpu' requested but no Intel XPU device is available "
            "(torch.xpu.is_available() is False).\n" + _INSTALL_HINT
        )

    if seed is None:
        if rng is None:
            rng = np.random.default_rng()
        seed = int(rng.integers(0, 2**31 - 1))
    seed = int(seed) & 0x7FFFFFFF

    dev = torch.device("xpu")
    dtype = torch.float32
    np_rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    sync = torch.xpu.synchronize

    if collect_from is not None and not (1 <= int(collect_from) <= int(n_iter)):
        raise ValueError(
            f"collect_from must be in [1, n_iter={n_iter}], got {collect_from}."
        )
    rows_np, cols_np, xvals_np, P, N = _support(X, Index, np.float32)
    n_obs = int(rows_np.size)
    n_blocks = patch_size**2
    nband = P // n_blocks

    rows = torch.from_numpy(rows_np).to(dev)
    cols = torch.from_numpy(cols_np).to(dev)
    xvals = torch.from_numpy(xvals_np).to(dev)
    if use_gp:
        RR = torch.from_numpy(_rr_blocks(R, patch_size, np.float32)).to(dev)
    else:
        # Non-GP BPFA (eq. 5): identity prior covariance; R ignored.
        RR = torch.eye(nband, device=dev, dtype=dtype).unsqueeze(0).repeat(
            n_blocks, 1, 1
        ).contiguous()
    PRR = RR * np.float32(P)
    eye = torch.eye(nband, device=dev, dtype=dtype)

    # State, atom-major layout: A_t (K,P), S_t (K,N), Z_t (K,N)
    if fixed_A is not None:
        A_fixed = np.asarray(fixed_A, dtype=np.float32)
        if A_fixed.shape != (P, K):
            raise ValueError(f"fixed_A must have shape {(P, K)}, got {A_fixed.shape}.")
        A_t = torch.from_numpy(np.ascontiguousarray(A_fixed.T)).to(dev)
    else:
        A_t = torch.randn((K, P), device=dev, dtype=dtype, generator=gen)
    S_t = torch.randn((K, N), device=dev, dtype=dtype, generator=gen)
    Z_t = torch.zeros((K, N), device=dev, dtype=torch.bool)
    tao_t = torch.ones(K, device=dev, dtype=dtype)
    Pi_t = torch.ones(K, device=dev, dtype=dtype)
    alpha = 1.0
    phi = 1.0

    a0, b0 = 1.0, N / 4.0
    c0 = d0 = e0 = f0 = a1 = b1 = 1e-5
    losses = []
    patch_mean_t = (
        torch.zeros((P, N), device=dev, dtype=dtype)
        if collect_from is not None
        else None
    )
    n_collected = 0

    def scatter(vals, idx, length):
        out = torch.zeros(length, device=dev, dtype=dtype)
        out.index_add_(0, idx, vals)
        return out

    def chol_batched(sig):
        # Fast path: no host sync. Jitter fallback only on failure.
        try:
            return torch.linalg.cholesky(sig)
        except RuntimeError:
            pass
        scale = float(sig.diagonal(dim1=-2, dim2=-1).abs().mean().cpu()) or 1.0
        jitter = 1e-6
        for _ in range(6):
            try:
                return torch.linalg.cholesky(sig + jitter * scale * eye)
            except RuntimeError:
                jitter *= 100.0
        raise RuntimeError("batched Cholesky failed even with jitter")

    for it in range(1, n_iter + 1):
        t0 = time.perf_counter()

        # Residual on the observed support: x - sum_k A Z S
        res = xvals.clone()
        for j in range(K):
            res -= A_t[j][rows] * (Z_t[j][cols].to(dtype) * S_t[j][cols])

        # ---- Sample A ----------------------------------------------------
        if fixed_A is None:
            for j in range(K):
                zc_f = Z_t[j][cols].to(dtype)
                s_col = S_t[j][cols]
                w = s_col * zc_f
                res1 = res + A_t[j][rows] * w
                diag_val = scatter(w * w, rows, P)
                mu_data = scatter(res1 * w, rows, P)
                sig = PRR * tao_t[j] + torch.diag_embed((phi * diag_val).view(n_blocks, nband))
                L = chol_batched(sig)
                # Two triangular solves beat cholesky_solve on XPU.
                rhs = mu_data.view(n_blocks, nband, 1)
                y = torch.linalg.solve_triangular(L, rhs, upper=False)
                mu = phi * torch.linalg.solve_triangular(L.mH, y, upper=True)
                eps = torch.randn((n_blocks, nband, 1), device=dev, dtype=dtype, generator=gen)
                draw = torch.linalg.solve_triangular(L.mH, eps, upper=True)
                A_t[j] = (draw + mu).view(P)
                res = res1 - A_t[j][rows] * w

        # ---- Sample Z ----------------------------------------------------
        for j in range(K):
            a_row = A_t[j][rows]
            s_col = S_t[j][cols]
            zc_f = Z_t[j][cols].to(dtype)
            res1 = res + a_row * (zc_f * s_col)
            a_sq_sum = scatter(a_row * a_row, cols, N)
            a_x = scatter(a_row * res1, cols, N)
            log_ratio = -(S_t[j] * S_t[j] * a_sq_sum * 0.5 - S_t[j] * a_x) * phi
            log_ratio = torch.clamp(log_ratio, -80.0, 80.0)
            temp_z = torch.exp(log_ratio) * Pi_t[j]
            p_one = temp_z / (temp_z + (1.0 - Pi_t[j]))
            new_z = torch.rand(N, device=dev, generator=gen) < p_one
            Z_t[j] = new_z
            res = res1 - a_row * (new_z[cols].to(dtype) * s_col)

        # ---- Sample S ----------------------------------------------------
        for j in range(K):
            a_row = A_t[j][rows]
            zc_f = Z_t[j][cols].to(dtype)
            res1 = res + a_row * (zc_f * S_t[j][cols])
            a_sq = scatter(zc_f * a_row * a_row, cols, N)
            a_x = scatter(zc_f * a_row * res1, cols, N)
            z_row = Z_t[j]
            sig_s = 1.0 / (alpha + phi * a_sq)
            mu_s = phi * sig_s * a_x
            e1 = torch.randn(N, device=dev, dtype=dtype, generator=gen)
            e2 = torch.randn(N, device=dev, dtype=dtype, generator=gen)
            new_s = torch.where(
                z_row,
                e1 * torch.sqrt(sig_s) + mu_s,
                e2 * float(np.sqrt(1.0 / alpha)),
            )
            S_t[j] = new_s
            res = res1 - a_row * (zc_f * new_s[cols])

        # ---- Hyper-parameters (scalars via NumPy) ------------------------
        z_sum = Z_t.sum(dim=1).cpu().numpy().astype(np.float64)
        Pi = np_rng.beta(a0 + z_sum, b0 + N - z_sum)
        Pi_t = torch.from_numpy(Pi.astype(np.float32)).to(dev)

        residual_sq = float(torch.sum(res * res).cpu())
        phi = float(np_rng.gamma(c0 + 0.5 * n_obs, 1.0 / (d0 + 0.5 * residual_sq)))

        s_flat = S_t.reshape(-1)
        alpha = float(
            np_rng.gamma(e0 + 0.5 * K * N, 1.0 / (f0 + 0.5 * float(torch.sum(s_flat * s_flat).cpu())))
        )

        if use_gp:
            A_blocks = A_t.view(K, n_blocks, nband)
            tmp = torch.einsum("bij,kbj->kbi", RR, A_blocks)
            quad = torch.einsum("kbi,kbi->k", A_blocks, tmp).cpu().numpy()
            # Shared tao (single GP precision 1/zeta1, Xing et al. §3):
            # Gamma(a1 + PK/2, b1 + (P/2) * sum_k A_k^T R^{-1} A_k), broadcast
            # to all atoms (tao stays a (K,) array for API compatibility).
            ai1 = a1 + 0.5 * P * K
            bi1 = b1 + 0.5 * float(np.sum(quad, dtype=np.float64)) * P
            tao_np = np.full(K, np_rng.gamma(shape=ai1, scale=1.0 / bi1))
            tao_t = torch.from_numpy(np.ascontiguousarray(tao_np, dtype=np.float32)).to(dev)
        else:
            tao_np = np.ones(K)  # non-GP: tao fixed at 1 (eq. 5 prior)

        mse = residual_sq / max(n_obs, 1)
        losses.append(mse)
        if patch_mean_t is not None and it >= collect_from:
            patch_mean_t += A_t.T @ (Z_t.to(dtype) * S_t)
            n_collected += 1
        if verbose:
            sync()
            print(f"iter: {it:4d}    time: {time.perf_counter() - t0:7.3f}s    mse: {mse:.6g}", flush=True)

    sync()
    A = A_t.T.contiguous().cpu().numpy()
    S = S_t.T.contiguous().cpu().numpy()
    Z = Z_t.T.contiguous().cpu().numpy()
    if patch_mean_t is not None:
        patch_mean = (patch_mean_t / max(n_collected, 1)).contiguous().cpu().numpy()
        del patch_mean_t
        return A, S, Z, tao_np, np.asarray(losses, dtype=float), patch_mean
    return A, S, Z, tao_np, np.asarray(losses, dtype=float)
