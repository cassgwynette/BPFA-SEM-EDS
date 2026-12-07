"""GPU (Intel XPU / Arc) prototype of the BPFA sparse Gibbs sampler.

This is an experimental backend for :mod:`bpfa_fast`, targeting the Intel
Arc B390 via PyTorch XPU.  It is *not* part of the default CPU package and
requires ``torch`` with XPU support.

Design notes
------------
* All sampler state (``A``, ``S``, ``Z``, residual) stays resident on the
  device; only scalars cross the bus each iteration.
* ``A``/``S``/``Z`` are stored transposed, ``(K, P)`` / ``(K, N)``, so each
  atom's vector is contiguous.
* Per-atom ``bincount`` calls become ``index_add_`` scatters over the full
  observation support (zero-weighted outside the atom's active set), which
  avoids boolean subset indexing and host synchronisation.
* The ``patch_size**2`` posterior blocks are factorised as one batched
  Cholesky; the mean uses ``cholesky_solve`` and the draw uses a triangular
  solve against ``L.T``.
* float32 only (Arc FP64 throughput is poor).
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp


def _support(X, Index, dtype):
    """Observed support (rows, cols, values) as NumPy arrays, CSC order."""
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
    """Block-diagonal inverse of R as (n_blocks, nband, nband) float32."""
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
    seed=0,
    device="xpu",
    verbose=False,
):
    """Sparse BPFA Gibbs sampler on an XPU device (prototype).

    Parameters mirror ``bpfa_fast.bpfa_gp`` (sparse method only).
    Returns ``(A, S, Z, tao, losses)`` as NumPy arrays with ``A``/``S``
    float32 and ``Z`` bool, in the original ``(P, K)`` / ``(N, K)`` layout.
    """
    import torch

    if device.startswith("xpu") and not torch.xpu.is_available():
        raise RuntimeError(
            "XPU device requested but torch.xpu.is_available() is False. "
            "Install a PyTorch build with XPU support (see GPU_PROTOTYPE.md)."
        )
    dev = torch.device(device)
    dtype = torch.float32
    np_rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) & 0x7FFFFFFF)
    sync = torch.xpu.synchronize if dev.type == "xpu" else lambda: None

    rows_np, cols_np, xvals_np, P, N = _support(X, Index, np.float32)
    n_obs = int(rows_np.size)
    n_blocks = patch_size**2
    nband = P // n_blocks

    rows = torch.from_numpy(rows_np).to(dev)
    cols = torch.from_numpy(cols_np).to(dev)
    xvals = torch.from_numpy(xvals_np).to(dev)
    PRR = torch.from_numpy(_rr_blocks(R, patch_size, np.float32) * np.float32(P)).to(dev)
    eye = torch.eye(nband, device=dev, dtype=dtype)

    # State, atom-major layout: A_t (K,P), S_t (K,N), Z_t (K,N)
    A_t = torch.randn((K, P), device=dev, dtype=dtype, generator=gen)
    S_t = torch.randn((K, N), device=dev, dtype=dtype, generator=gen)
    Z_t = torch.zeros((K, N), device=dev, dtype=torch.bool)
    tao_t = torch.ones(K, device=dev, dtype=dtype)
    Pi_t = torch.ones(K, device=dev, dtype=dtype)
    alpha = 1.0
    phi = 1.0
    Pi = np.ones(K, dtype=np.float64)

    a0, b0 = 1.0, N / 4.0
    c0 = d0 = e0 = f0 = a1 = b1 = 1e-5
    losses = []

    def scatter(vals, length):
        out = torch.zeros(length, device=dev, dtype=dtype)
        out.index_add_(0, rows if length == P else cols, vals)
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
        for j in range(K):
            zc_f = Z_t[j][cols].to(dtype)
            s_col = S_t[j][cols]
            w = s_col * zc_f
            res1 = res + A_t[j][rows] * w
            diag_val = scatter(w * w, P)
            mu_data = scatter(res1 * w, P)
            sig = PRR * tao_t[j] + torch.diag_embed((phi * diag_val).view(n_blocks, nband))
            L = chol_batched(sig)
            # Two triangular solves beat cholesky_solve on XPU (microbench).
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
            a_sq_sum = scatter(a_row * a_row, N)
            a_x = scatter(a_row * res1, N)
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
            a_sq = scatter(zc_f * a_row * a_row, N)
            a_x = scatter(zc_f * a_row * res1, N)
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

        residual_sq = float(torch.dot(res, res).cpu())
        phi = float(np_rng.gamma(c0 + 0.5 * n_obs, 1.0 / (d0 + 0.5 * residual_sq)))

        s_flat = S_t.reshape(-1)
        alpha = float(
            np_rng.gamma(e0 + 0.5 * K * N, 1.0 / (f0 + 0.5 * float(torch.dot(s_flat, s_flat).cpu())))
        )

        A_blocks = A_t.view(K, n_blocks, nband)
        tmp = torch.einsum("bij,kbj->kbi", PRR / float(P), A_blocks)
        quad = torch.einsum("kbi,kbi->k", A_blocks, tmp).cpu().numpy()
        ai1 = a1 + P / 2.0
        bi1 = b1 + 0.5 * quad * P
        tao_np = np_rng.gamma(shape=ai1, scale=1.0 / bi1)
        tao_t = torch.from_numpy(np.ascontiguousarray(tao_np, dtype=np.float32)).to(dev)

        mse = residual_sq / max(n_obs, 1)
        losses.append(mse)
        if verbose:
            sync()
            print(f"iter: {it:4d}    time: {time.perf_counter() - t0:7.3f}s    mse: {mse:.6g}", flush=True)

    sync()
    A = A_t.T.contiguous().cpu().numpy()
    S = S_t.T.contiguous().cpu().numpy()
    Z = Z_t.T.contiguous().cpu().numpy()
    return A, S, Z, tao_np, np.asarray(losses, dtype=float)
