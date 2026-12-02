"""Unit tests for BPFA helper functions."""

import numpy as np
import pytest
import scipy.sparse as sp

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bpfa.block_ops import blockinv, blockchol
from bpfa.cov_matrix import cov_matrix
from bpfa.sparse_mult import sparse_mult
from bpfa.vectorize_patch import vectorize_patch
from bpfa.inpainting_output import inpainting_output
from bpfa.missing_band import missing_band


# --------------------------------------------------------------------------
# blockinv / blockchol
# --------------------------------------------------------------------------

def _random_block_diag(n_blocks, bs, rng):
    A = np.zeros((n_blocks * bs, n_blocks * bs))
    for i in range(n_blocks):
        M = rng.standard_normal((bs, bs))
        blk = M @ M.T + bs * np.eye(bs)
        A[i * bs:(i + 1) * bs, i * bs:(i + 1) * bs] = blk
    return A


def test_blockinv_matches_scipy():
    rng = np.random.default_rng(1)
    # patch_size=2 -> 4 blocks of size nband
    A = _random_block_diag(4, 5, rng)
    Ainv = blockinv(A, 2)
    np.testing.assert_allclose(Ainv @ A, np.eye(20), atol=1e-10)


def test_blockchol_reconstructs():
    rng = np.random.default_rng(2)
    A = _random_block_diag(4, 5, rng)
    U = blockchol(A, 2)
    # MATLAB convention: U.T @ U == A
    np.testing.assert_allclose(U.T @ U, A, atol=1e-10)
    # Upper-triangular check
    assert np.allclose(U, np.triu(U))


def test_blockchol_full_band():
    # patch_size=1 -> single block (nband = n)
    rng = np.random.default_rng(3)
    A = _random_block_diag(1, 6, rng)
    U = blockchol(A, 1)
    np.testing.assert_allclose(U.T @ U, A, atol=1e-10)


# --------------------------------------------------------------------------
# cov_matrix
# --------------------------------------------------------------------------

def test_cov_matrix_no_missing():
    w = np.array([1.0, 2.0, 3.0, 4.0])
    miss = np.zeros(4 * 4, dtype=bool)  # patch_size=2 -> 16 rows
    R, Ron, Rn = cov_matrix(w, omega=2.0, patch_size=2, miss_index=miss)
    assert R.shape == (16, 16)
    assert Ron.shape == (0, 16)
    assert Rn.shape == (0, 0)
    # Block-diagonal: 4 blocks of 4x4
    kernel = np.exp(-np.abs(w[:, None] - w[None, :]) / 2.0)
    for i in range(4):
        np.testing.assert_allclose(R[i*4:(i+1)*4, i*4:(i+1)*4], kernel)
        for j in range(4):
            if i != j:
                assert np.allclose(R[i*4:(i+1)*4, j*4:(j+1)*4], 0)


def test_cov_matrix_with_missing():
    w = np.arange(1.0, 6.0)  # 5 bands
    ps = 2
    nband = 5
    miss = np.zeros(nband * ps**2, dtype=bool)
    # Mark band 3 (0-based idx 2) as missing
    for r in range(nband * ps**2):
        if r % nband == 2:
            miss[r] = True
    R, Ron, Rn = cov_matrix(w, omega=10.0, patch_size=ps, miss_index=miss)
    n_obs = (~miss).sum()
    n_miss = miss.sum()
    assert R.shape == (n_obs, n_obs)
    assert Ron.shape == (n_miss, n_obs)
    assert Rn.shape == (n_miss, n_miss)
    # Symmetry
    np.testing.assert_allclose(R, R.T)
    np.testing.assert_allclose(Rn, Rn.T)


# --------------------------------------------------------------------------
# sparse_mult
# --------------------------------------------------------------------------

def test_sparse_mult_dense_and_sparse():
    rng = np.random.default_rng(4)
    P, N = 6, 8
    Y = (rng.random((P, N)) < 0.3).astype(float)
    D = rng.standard_normal(P)
    S = rng.standard_normal(N)
    expected = D[:, None] * Y * S[None, :]
    out_dense = sparse_mult(Y, D, S)
    np.testing.assert_allclose(out_dense, expected)
    out_sparse = sparse_mult(sp.csr_matrix(Y), D, S)
    np.testing.assert_allclose(out_sparse, expected)


# --------------------------------------------------------------------------
# vectorize_patch / inpainting_output round-trip
# --------------------------------------------------------------------------

def test_vectorize_inpaint_roundtrip():
    rng = np.random.default_rng(5)
    n1, n2, n3 = 8, 7, 3
    ps = 2
    Y = rng.random((n1, n2, n3))
    mask = np.ones((n1, n2), dtype=bool)

    X, Index, Itab, Jtab = vectorize_patch(Y, mask, ps, step=1)
    assert X.shape == (ps**2 * n3, (n1 - ps + 1) * (n2 - ps + 1))
    assert Index.nnz == X.size  # fully observed

    # Feeding X straight to the reconstruction must reproduce Y
    rec = inpainting_output(X, ps, n1, n2, Itab, Jtab)
    np.testing.assert_allclose(rec, Y, atol=1e-12)


def test_vectorize_respects_mask():
    rng = np.random.default_rng(6)
    n1, n2, n3 = 6, 6, 2
    ps = 2
    Y = rng.random((n1, n2, n3))
    mask = rng.random((n1, n2)) < 0.5
    X, Index, Itab, Jtab = vectorize_patch(Y, mask, ps)
    Id = Index.toarray()
    # Index is a binary {0,1} mask; X stores raw pixel values regardless of mask
    # (the Gibbs sampler uses Index to gate which entries participate in the likelihood).
    assert set(np.unique(Id)) <= {0.0, 1.0}
    # Fully-observed mask should give a fully-True Index
    mask_full = np.ones((n1, n2), dtype=bool)
    _, Index_full, _, _ = vectorize_patch(Y, mask_full, ps)
    assert Index_full.nnz == Index_full.shape[0] * Index_full.shape[1]


def test_vectorize_step_grid():
    n1, n2, n3 = 10, 10, 1
    ps = 4
    Y = np.ones((n1, n2, n3))
    mask = np.ones((n1, n2), dtype=bool)
    X, Index, Itab, Jtab = vectorize_patch(Y, mask, ps, step=3)
    # Grid: 0,3,6 then last valid position 6? n1-ps = 6, so 0,3,6
    assert list(Itab) == [0, 3, 6]
    assert list(Jtab) == [0, 3, 6]


# --------------------------------------------------------------------------
# missing_band
# --------------------------------------------------------------------------

def test_missing_band_selection():
    rng = np.random.default_rng(7)
    n_band, ps, N = 6, 2, 4
    P = n_band * ps**2
    X = rng.standard_normal((P, N))
    Index = sp.csc_matrix(rng.random((P, N)) < 0.7)
    Xo, Io, MissIndex = missing_band(0.5, n_band, ps, X, Index, rng=rng)

    n_keep = int(np.ceil(0.5 * n_band))
    assert Xo.shape[0] == n_keep * ps**2
    assert MissIndex.shape == (P,)
    # Every row maps to a band; missing rows are the complement
    obs_rows = np.nonzero(~MissIndex)[0]
    assert len(obs_rows) == n_keep * ps**2
    # Observed rows of X preserved in Xo
    np.testing.assert_allclose(Xo, X[obs_rows, :])
    Io_dense = Io.toarray() if sp.issparse(Io) else Io
    np.testing.assert_allclose(Io_dense, Index.toarray()[obs_rows, :])


# --------------------------------------------------------------------------
# PSNR sanity helper used by demo
# --------------------------------------------------------------------------

def test_demo_psnr_helper():
    import demo
    rng = np.random.default_rng(8)
    img = rng.random((4, 4, 2))
    noisy = img + 0.1
    val = demo.compute_psnr(noisy, img, maxval=1.0)
    assert val > 10 and np.isfinite(val)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
