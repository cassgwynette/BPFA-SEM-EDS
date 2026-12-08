"""Equivalence checks: CPU (bpfa_fast) vs GPU (bpfa_gpu) sampler.

1. Kernel level: identical SPD blocks / RHS / noise -> posterior mean and draw
   from CPU block_ops vs XPU batched Cholesky + triangular solves.
2. Sampler level: same seed -> loss trajectories, reconstruction correlation.
3. Repeatability: GPU run twice with the same seed.

Run with the GPU venv python::

    /home/cassandra/bpfa-gpu-venv/bin/python check_gpu_equivalence.py
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch

import bpfa as ref
import bpfa_fast as fast
from bpfa_fast.block_ops import (
    block_chol,
    block_chol_cov_factor,
    block_chol_solve,
)
from bpfa_gpu import bpfa_gp_gpu


def test_kernels():
    print("[1] kernel equivalence (identical inputs)")
    rng = np.random.default_rng(0)
    nb, nband = 4, 32
    blocks = []
    for _ in range(nb):
        M = rng.standard_normal((nband, nband)).astype(np.float32)
        blocks.append(M @ M.T + nband * np.eye(nband, dtype=np.float32))
    sig = np.zeros((nb * nband, nb * nband), dtype=np.float32)
    for i, B in enumerate(blocks):
        sl = slice(i * nband, (i + 1) * nband)
        sig[sl, sl] = B
    mu_data = rng.standard_normal(nb * nband).astype(np.float32)
    eps = rng.standard_normal(nb * nband).astype(np.float32)

    # CPU path
    U = block_chol(sig, patch_size=2)
    mu_cpu = block_chol_solve(U, mu_data, patch_size=2)
    draw_cpu = block_chol_cov_factor(U, eps, patch_size=2)

    # GPU path
    dev = "xpu"
    sig_t = torch.from_numpy(np.stack(blocks)).to(dev)
    L = torch.linalg.cholesky(sig_t)
    rhs = torch.from_numpy(mu_data.reshape(nb, nband, 1)).to(dev)
    y = torch.linalg.solve_triangular(L, rhs, upper=False)
    mu_gpu = torch.linalg.solve_triangular(L.mH, y, upper=True).cpu().numpy().ravel()
    eps_t = torch.from_numpy(eps.reshape(nb, nband, 1)).to(dev)
    draw_gpu = (
        torch.linalg.solve_triangular(L.mH, eps_t, upper=True).cpu().numpy().ravel()
    )

    def rel(a, b):
        return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))

    print(f"    posterior mean rel err : {rel(mu_gpu, mu_cpu):.3e}")
    print(f"    posterior draw rel err : {rel(draw_gpu, draw_cpu):.3e}")
    print(f"    factor  U^T U vs sig   : {rel((U.T @ U), sig):.3e} (cpu)")
    Lb = L.cpu().numpy()
    recon = np.einsum("bij,bkj->bik", Lb, Lb)
    print(f"    factor  L L^T vs sig   : {rel(recon, np.stack(blocks)):.3e} (gpu)")


def synth(n1=24, n2=24, nb=12):
    t = np.arange(nb) / nb
    s1 = np.exp(-((t - 0.3) ** 2) / 0.02)
    s2 = np.exp(-((t - 0.7) ** 2) / 0.02)
    x = np.linspace(0, 1, n1)
    y = np.linspace(0, 1, n2)
    m1 = np.exp(-((x[:, None] - 0.3) ** 2 + (y[None, :] - 0.3) ** 2) / 0.1)
    m2 = np.exp(-((x[:, None] - 0.7) ** 2 + (y[None, :] - 0.7) ** 2) / 0.1)
    return m1[:, :, None] * s1 + m2[:, :, None] * s2


def test_sampler():
    print("[2] sampler equivalence (same seed, small problem)")
    rng = np.random.default_rng(1)
    Y = synth()
    mask = rng.random((24, 24)) < 0.25
    X, Index, _, _ = ref.vectorize_patch(Y, mask, 2, 1, sparse=True)
    P = X.shape[0]
    R, _, _ = ref.cov_matrix(
        np.arange(1, 13, dtype=float), 12.0, 2, np.zeros(P, dtype=bool)
    )
    common = dict(K=16, patch_size=2, n_iter=15, method="sparse")
    A_c, S_c, Z_c, _, l_c = fast.bpfa_gp(
        X, Index, R, rng=np.random.default_rng(3), dtype=np.float32,
        blas_threads=1, **common,
    )
    gpu_kw = {k: v for k, v in common.items() if k != "method"}
    A_g, S_g, Z_g, _, l_g = bpfa_gp_gpu(X, Index, R, seed=3, **gpu_kw)

    rec_c = A_c @ (Z_c * S_c).T
    rec_g = A_g @ (Z_g * S_g).T
    corr = float(np.corrcoef(rec_c.ravel(), rec_g.ravel())[0, 1])
    rel = float(np.linalg.norm(rec_g - rec_c) / np.linalg.norm(rec_c))
    print(f"    CPU final MSE {l_c[-1]:.6g}   GPU final MSE {l_g[-1]:.6g}")
    print(f"    loss-traj corr {np.corrcoef(l_c, l_g)[0,1]:.4f}")
    print(f"    reconstruction corr {corr:.5f}  rel diff {rel:.3f}")
    print(f"    Z agreement {np.mean(Z_c == Z_g):.3f}  (CPU Zsum={Z_c.sum()} GPU Zsum={Z_g.sum()})")
    print(f"    bitwise identical A? {np.array_equal(A_c, A_g)}  losses? {np.array_equal(l_c, l_g)}")


def test_repeatability():
    print("[3] GPU repeatability (same seed twice)")
    rng = np.random.default_rng(1)
    Y = synth()
    mask = rng.random((24, 24)) < 0.25
    X, Index, _, _ = ref.vectorize_patch(Y, mask, 2, 1, sparse=True)
    P = X.shape[0]
    R, _, _ = ref.cov_matrix(
        np.arange(1, 13, dtype=float), 12.0, 2, np.zeros(P, dtype=bool)
    )
    kw = dict(K=8, patch_size=2, n_iter=3)
    A1 = bpfa_gp_gpu(X, Index, R, seed=7, **kw)[0]
    A2 = bpfa_gp_gpu(X, Index, R, seed=7, **kw)[0]
    print(f"    max |A1-A2| = {np.abs(A1 - A2).max():.3e}  exact={np.array_equal(A1, A2)}")


if __name__ == "__main__":
    test_kernels()
    test_sampler()
    test_repeatability()
