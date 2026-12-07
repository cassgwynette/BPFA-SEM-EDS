"""End-to-end pipeline tests for the BPFA Python port."""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bpfa import bpfa, bpfa_gp, cov_matrix, vectorize_patch, missing_band, \
    gp_predict, inpainting_output
from bpfa.cov_matrix import cov_matrix


def _synth_hsi(n1=16, n2=16, n_band=6, rng=None):
    """Small, easy HSI: 2 smooth endmembers."""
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


def test_bpfa_gp_runs_and_shapes():
    rng = np.random.default_rng(1)
    n1, n2, n_band, ps = 10, 10, 4, 2
    Y = _synth_hsi(n1, n2, n_band, rng)
    mask = rng.random((n1, n2)) < 0.8
    X, Index, Itab, Jtab = vectorize_patch(Y, mask, ps)

    P = ps**2 * n_band
    miss = np.zeros(P, dtype=bool)
    R, _, _ = cov_matrix(np.arange(1, n_band + 1, dtype=float), 2.0, ps, miss)

    A, S, Z, tao, losses = bpfa_gp(X, Index, R, K=8, patch_size=ps, n_iter=3, rng=rng)
    assert A.shape == (P, 8)
    assert S.shape == (X.shape[1], 8)
    assert Z.shape == (X.shape[1], 8)
    assert Z.dtype == np.bool_ if hasattr(Z, "dtype") else True
    assert tao.shape == (8,)
    assert losses.shape == (3,)
    assert np.all(np.isfinite(losses))
    assert np.all(np.isfinite(A)) and np.all(np.isfinite(S))


def test_bpfa_full_pipeline_improves_over_zero_fill():
    rng = np.random.default_rng(2)
    n1, n2, n_band, ps = 16, 16, 5, 2
    Y = _synth_hsi(n1, n2, n_band, rng)
    mask = rng.random((n1, n2)) < 0.25  # 25% sampled

    Xhat = bpfa(Y, mask, ps, n_iter=25, K=16, omega=float(n_band), rng=rng)

    assert Xhat.shape == Y.shape
    assert np.all(np.isfinite(Xhat))

    def psnr(rec, ref):
        mse = np.mean((rec - ref) ** 2)
        return 20 * np.log10(ref.max() / np.sqrt(mse))

    # Zero fill baseline: observed pixels kept, rest zero
    zero_fill = Y * np.broadcast_to(mask[:, :, None], Y.shape)
    p_zero = psnr(zero_fill, Y)
    p_bpfa = psnr(Xhat, Y)
    assert p_bpfa > p_zero, (
        f"BPFA PSNR {p_bpfa:.2f} should beat zero-fill {p_zero:.2f}"
    )


def test_missing_band_gp_pipeline_runs():
    rng = np.random.default_rng(3)
    n1, n2, n_band, ps = 12, 12, 6, 2
    Y = _synth_hsi(n1, n2, n_band, rng)
    mask = rng.random((n1, n2)) < 0.8
    wavelength = np.arange(1, n_band + 1, dtype=float)

    X, Index, Itab, Jtab = vectorize_patch(Y, mask, ps)
    Xo, Io, MissIndex = missing_band(0.6, n_band, ps, X, Index, rng=rng)
    R, Ron, Rn = cov_matrix(wavelength, 4.0, ps, MissIndex)

    A, S, Z, tao, _losses = bpfa_gp(Xo, Io, R, K=8, patch_size=ps, n_iter=5, rng=rng)
    A_pre = gp_predict(A, R, Ron, Rn, tao, ps, 8)

    n_miss_rows = MissIndex.sum()
    assert A_pre.shape == (n_miss_rows, 8)

    rec_missing = inpainting_output(A_pre @ (Z * S).T, ps, n1, n2, Itab, Jtab)

    # The missing-band reconstruction contains exactly the missing bands
    # (band order follows the original band order, restricted to missing).
    band_miss = MissIndex[:n_band]
    n_miss_bands = int(band_miss.sum())
    assert rec_missing.shape == (n1, n2, n_miss_bands)
    assert np.all(np.isfinite(rec_missing))


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
