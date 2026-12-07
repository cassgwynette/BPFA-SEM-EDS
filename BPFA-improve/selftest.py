"""Self-checks for the optimised BPFA implementation.

Run from this directory::

    python selftest.py

The script verifies the block linear algebra, exercises both samplers, and
compares end-to-end reconstruction quality against the reference implementation.
It does not modify any file in ``BPFA-python``.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpfa as ref  # noqa: E402
import bpfa_fast as fast  # noqa: E402
from bpfa_fast.block_ops import (  # noqa: E402
    block_chol,
    block_chol_cov_factor,
    block_chol_solve,
    block_inv,
)


def _block_diag(rng, n_blocks, nband, dtype):
    blocks = []
    for _ in range(n_blocks):
        M = rng.standard_normal((nband, nband)).astype(dtype)
        blocks.append(M @ M.T + nband * np.eye(nband, dtype=dtype))
    A = np.zeros((n_blocks * nband, n_blocks * nband), dtype=dtype)
    for i, B in enumerate(blocks):
        sl = slice(i * nband, (i + 1) * nband)
        A[sl, sl] = B
    return A


def test_block_ops():
    print("[1] block Cholesky / triangular solve")
    rng = np.random.default_rng(0)
    for dtype, rtol in ((np.float64, 1e-10), (np.float32, 1e-4)):
        A = _block_diag(rng, 4, 7, dtype)
        U = block_chol(A, patch_size=2)
        recon = U.T @ U
        err_factor = np.linalg.norm(recon - A) / np.linalg.norm(A)
        b = rng.standard_normal(A.shape[0]).astype(dtype)
        x = block_chol_solve(U, b, patch_size=2)
        err_solve = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
        Ainv = block_inv(A, patch_size=2)
        err_inv = np.linalg.norm(Ainv @ A - np.eye(A.shape[0])) / np.sqrt(A.shape[0])
        # Sampling factor: X = U^{-T}, so X X.T should equal A^{-1}.
        F = block_chol_cov_factor(U, np.eye(A.shape[0], dtype=dtype), patch_size=2)
        err_cov = np.linalg.norm(F @ F.T - Ainv) / np.linalg.norm(Ainv)
        ok = (
            err_factor < rtol
            and err_solve < rtol
            and err_inv < rtol
            and err_cov < 10 * rtol
        )
        print(
            f"    {np.dtype(dtype).name}: factor={err_factor:.2e} "
            f"solve={err_solve:.2e} inv={err_inv:.2e} "
            f"cov-factor={err_cov:.2e} {'PASS' if ok else 'FAIL'}"
        )
        assert ok


def _synth_hsi(n1=24, n2=24, n_band=12, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    t = np.arange(n_band) / n_band
    s1 = np.exp(-((t - 0.3) ** 2) / 0.02)
    s2 = np.exp(-((t - 0.7) ** 2) / 0.02)
    x = np.linspace(0, 1, n1)
    y = np.linspace(0, 1, n2)
    m1 = np.exp(-((x[:, None] - 0.3) ** 2 + (y[None, :] - 0.3) ** 2) / 0.1)
    m2 = np.exp(-((x[:, None] - 0.7) ** 2 + (y[None, :] - 0.7) ** 2) / 0.1)
    return m1[:, :, None] * s1 + m2[:, :, None] * s2


def _psnr(rec, ref_image):
    mse = float(np.mean((rec - ref_image) ** 2))
    return 20.0 * np.log10(ref_image.max() / np.sqrt(mse))


def test_samplers():
    print("[2] sampler shapes, dtypes and losses")
    rng = np.random.default_rng(1)
    n1, n2, n_band, ps = 12, 12, 8, 2
    Y = _synth_hsi(n1, n2, n_band, rng)
    mask = rng.random((n1, n2)) < 0.25
    X, Index, Itab, Jtab = ref.vectorize_patch(Y, mask, ps, sparse=True)

    P = ps ** 2 * n_band
    R, _, _ = ref.cov_matrix(
        np.arange(1, n_band + 1, dtype=float), float(n_band), ps,
        np.zeros(P, dtype=bool),
    )

    with contextlib.redirect_stdout(io.StringIO()):
        A0, S0, Z0, tao0, loss0 = ref.bpfa_gp(
            X, Index, R, K=8, patch_size=ps, n_iter=4,
            rng=np.random.default_rng(7), method="sparse",
        )
    A1, S1, Z1, tao1, loss1 = fast.bpfa_gp(
        X, Index, R, K=8, patch_size=ps, n_iter=4,
        rng=np.random.default_rng(7), method="sparse",
        dtype=np.float32, blas_threads=1,
    )
    A2, S2, Z2, tao2, loss2 = fast.bpfa_gp(
        X, Index, R, K=8, patch_size=ps, n_iter=4,
        rng=np.random.default_rng(7), method="sparse",
        dtype=np.float64, blas_threads=1,
    )

    assert A1.shape == A0.shape == (P, 8)
    assert S1.shape == S0.shape
    assert Z1.dtype == np.bool_
    assert A1.dtype == np.float32 and A2.dtype == np.float64
    for name, arrs, losses in (
        ("reference", (A0, S0), loss0),
        ("fast32", (A1, S1), loss1),
        ("fast64", (A2, S2), loss2),
    ):
        finite = all(np.all(np.isfinite(a)) for a in arrs)
        print(f"    {name:10s} finite={finite} final MSE={losses[-1]:.6g}")
        assert finite

    # Both fast variants should make progress; float32 and float64 MSEs are
    # close even though the stochastic trajectories are not identical.
    rel = abs(loss1[-1] - loss2[-1]) / max(abs(loss2[-1]), 1e-12)
    print(f"    float32 vs float64 final-MSE relative difference: {rel:.2%}")
    assert rel < 0.25, rel


def test_end_to_end():
    print("[3] end-to-end reconstruction quality")
    rng = np.random.default_rng(2)
    n1, n2, n_band, ps = 24, 24, 12, 2
    Y = _synth_hsi(n1, n2, n_band, rng)
    mask = rng.random((n1, n2)) < 0.25

    common = dict(K=16, n_iter=20, omega=float(n_band), step=1)
    with contextlib.redirect_stdout(io.StringIO()):
        rec_ref = ref.bpfa(Y, mask, ps, rng=np.random.default_rng(3), **common)
    rec_fast = fast.bpfa(
        Y, mask, ps, rng=np.random.default_rng(3),
        dtype=np.float32, blas_threads=1, **common
    )

    zero_fill = Y * np.broadcast_to(mask[:, :, None], Y.shape)
    p_zero = _psnr(zero_fill, Y)
    p_ref = _psnr(rec_ref, Y)
    p_fast = _psnr(rec_fast, Y)
    print(f"    zero-fill: {p_zero:6.2f} dB")
    print(f"    reference: {p_ref:6.2f} dB")
    print(f"    fast32:    {p_fast:6.2f} dB")
    assert rec_fast.shape == Y.shape
    assert np.all(np.isfinite(rec_fast))
    assert p_fast > p_zero, (p_fast, p_zero)
    assert p_fast > p_ref - 3.0, (p_fast, p_ref)


def main():
    test_block_ops()
    test_samplers()
    test_end_to_end()
    print("\nAll self-checks passed.")


if __name__ == "__main__":
    main()
