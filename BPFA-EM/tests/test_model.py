import numpy as np
import pytest
from bpfa_em import BPFAEM, reconstruct


def smooth_image(h=48, w=48, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = 120.0 + 45.0 * np.sin(xx / 5.0) * np.cos(yy / 7.0)
    img += 30.0 * np.exp(-(((xx - 15) ** 2 + (yy - 18) ** 2) / 18.0))
    img[30:40, 5:12] += 60.0
    img += rng.normal(0, 1.0, size=(h, w))
    return img


def psnr(ref, est):
    mse = float(np.mean((ref - est) ** 2))
    peak = float(np.ptp(ref)) or 1.0
    return 20 * np.log10(peak) - 10 * np.log10(mse)


def test_inpainting_beats_masked_baseline():
    img = smooth_image()
    rng = np.random.default_rng(3)
    mask = rng.random(img.shape) < 0.3
    model = BPFAEM(K=48, patch_size=8, batch_size=256, n_epochs=2, seed=0)
    result = model.fit_reconstruct(img, mask)
    rec = result.reconstruction
    assert rec.shape == img.shape
    assert np.all(np.isfinite(rec))
    masked_in = np.where(mask, img, 0.0)
    assert psnr(img, rec) > psnr(img, masked_in) + 3.0
    assert model.dictionary_.shape == (64, 48)
    assert np.all(np.linalg.norm(model.dictionary_, axis=0) > 0)
    assert np.all((model.pi_mean_ > 0) & (model.pi_mean_ < 1))
    assert len(model.history_) >= 2
    assert all(np.isfinite(h["observed_mse_scaled"]) for h in model.history_)


def test_cube_reconstruction():
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:24, 0:24]
    cube = np.stack([
        80 + 30 * np.sin(xx / 4.0),
        60 + 25 * np.cos(yy / 5.0),
        40 + 20 * np.sin((xx + yy) / 6.0),
    ], axis=2) + rng.normal(0, 1.0, size=(24, 24, 3))
    mask = rng.random(cube.shape) < 0.4
    result = reconstruct(cube, mask, K=32, patch_size=6, batch_size=256,
                         n_epochs=1, seed=1)
    assert result.reconstruction.shape == cube.shape
    assert np.all(np.isfinite(result.reconstruction))
    assert result.dictionary.shape == (6 * 6 * 3, 32)
    assert result.data_scale > 0


def test_partial_fit_streaming():
    rng = np.random.default_rng(5)
    model = BPFAEM(K=16, patch_size=8, batch_size=16, n_epochs=1, seed=2)
    for _ in range(5):
        X = rng.normal(100, 20, size=(16, 64))
        model.partial_fit(X)
    assert model.t_ == 5
    assert len(model.history_) == 5
    assert np.all(model.a_ > 0) and np.all(model.b_ > 0)
    assert np.all(np.isfinite(model.dictionary_))
    codes = model.sparse_code(rng.normal(100, 20, size=(4, 64)))
    assert codes.weights.shape == (4, 16)


def test_constant_schedule_and_pi0():
    model = BPFAEM(K=100, pi0=0.02, schedule="constant", rho0=0.3, seed=0)
    assert model.gamma == pytest.approx(2.0)
    rng = np.random.default_rng(6)
    model.partial_fit(rng.normal(size=(8, 36)))
    assert model.history_[-1]["rho"] == pytest.approx(0.3)


def test_update_precisions_smoke():
    img = smooth_image(32, 32, seed=7)
    rng = np.random.default_rng(8)
    mask = rng.random(img.shape) < 0.4
    model = BPFAEM(K=24, patch_size=6, batch_size=128, n_epochs=1,
                   update_precisions=True, seed=0)
    model.fit_reconstruct(img, mask)
    assert model.gamma_w_ > 0 and model.gamma_d_ > 0 and model.sigma2_ > 0
    assert np.all(np.isfinite(model.dictionary_))


def test_parameter_validation():
    with pytest.raises(ValueError):
        BPFAEM(K=0)
    with pytest.raises(ValueError):
        BPFAEM(K=10, gamma=10)  # gamma must be < K
    with pytest.raises(ValueError):
        BPFAEM(kappa=0.4)  # Sertoglu requires kappa in (1/2, 1]
    with pytest.raises(ValueError):
        BPFAEM(sigma=-1)
    with pytest.raises(ValueError):
        BPFAEM(patch_size=4, step=8).fit(np.zeros((16, 16)))


def _unit_dictionary(rng, n=16, k=8):
    D = rng.standard_normal((n, k))
    return D / np.linalg.norm(D, axis=0)


def test_pi_init_counts_with_supplied_dictionary():
    # Regression: pi_init_counts was ignored when dictionary= was
    # supplied (batch_size was always used as the pseudo-count).
    rng = np.random.default_rng(0)
    D = _unit_dictionary(rng)
    # pi0 = gamma/K = 1/8; a = alpha*pi0 + pi0*pseudo with alpha=1.
    m0 = BPFAEM(K=8, dictionary=D, pi_init_counts=0, batch_size=10)
    assert m0.a_[0] == pytest.approx(0.125)
    m1000 = BPFAEM(K=8, dictionary=D, pi_init_counts=1000, batch_size=10)
    assert m1000.a_[0] == pytest.approx(125.125)
    m_default = BPFAEM(K=8, dictionary=D, batch_size=10)
    assert m_default.a_[0] == pytest.approx(1.375)  # pseudo defaults to batch_size


def test_sparse_code_nonfinite_entries_are_unobserved():
    # sparse_code must match partial_fit: NaN/inf entries are treated
    # as unobserved even when the mask marks them observed.
    rng = np.random.default_rng(0)
    model = BPFAEM(K=8, dictionary=_unit_dictionary(rng), seed=0)
    X = rng.normal(size=(2, 16))
    X[0, 3] = np.nan
    X[1, 5] = np.inf
    M = np.ones(X.shape, dtype=bool)
    codes = model.sparse_code(X, M)
    assert np.all(np.isfinite(codes.weights))

    X2 = X.copy()
    X2[0, 3] = 0.0
    X2[1, 5] = 0.0
    M2 = M.copy()
    M2[0, 3] = M2[1, 5] = False
    codes2 = model.sparse_code(X2, M2)
    np.testing.assert_allclose(codes.weights, codes2.weights)
    np.testing.assert_allclose(codes.predictions, codes2.predictions)

    with pytest.raises(ValueError, match="mask shape"):
        model.sparse_code(X, np.ones(16, dtype=bool))


def test_patch_size_mutation_after_fit_is_not_ignored():
    # Regression: _grid_for cached only on shape/channels, so changing
    # patch_size/step after fit was silently ignored.
    rng = np.random.default_rng(0)
    img = rng.normal(size=(24, 24)) * 10 + 100
    model = BPFAEM(K=8, patch_size=4, batch_size=32, n_epochs=1, seed=0)
    model.fit(img)
    model.patch_size = 8
    with pytest.raises(ValueError, match="patch_len"):
        model.reconstruct(img)

    model2 = BPFAEM(K=8, patch_size=4, step=2, batch_size=32, n_epochs=1, seed=0)
    model2.fit(img)
    model2.step = 4
    rec = model2.reconstruct(img)
    assert rec.shape == img.shape and np.all(np.isfinite(rec))
    assert model2._grid.step == 4


def test_zero_epochs_without_dictionary_errors_clearly():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(16, 16)) * 10 + 100
    with pytest.raises(RuntimeError, match="no dictionary"):
        BPFAEM(K=8, patch_size=4, n_epochs=0, seed=0).fit_reconstruct(img)
    # n_epochs=0 with a supplied dictionary is the intended
    # coding-only path and must still work.
    model = BPFAEM(
        K=8, patch_size=4, n_epochs=0,
        dictionary=_unit_dictionary(rng), seed=0,
    )
    rec = model.reconstruct(img)
    assert rec.shape == img.shape and np.all(np.isfinite(rec))
