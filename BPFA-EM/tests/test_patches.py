import numpy as np
import pytest
from bpfa_em.patches import PatchGrid, fold_patches, patch_origins, unwrap_batch


def test_patch_origins_appends_last():
    assert patch_origins(10, 4, 1).tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert patch_origins(10, 4, 3).tolist() == [0, 3, 6]
    with pytest.raises(ValueError):
        patch_origins(3, 4, 1)
    # step > patch would leave rows/cols uncovered (PatchGrid already
    # forbids it; the standalone helper must too).
    with pytest.raises(ValueError, match="must be <= patch_size"):
        patch_origins(10, 4, 8)


def test_unwrap_wrap_roundtrip():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(14, 18, 3))
    mask = rng.random(data.shape) < 0.7
    grid = PatchGrid(shape=data.shape[:2], channels=3, patch_size=(5, 4), step=2)
    oy, ox = grid.all_origins()
    X, M = unwrap_batch(data, mask, grid, np.arange(grid.n_patches))
    assert X.shape == (grid.n_patches, grid.patch_len)
    assert M.shape == X.shape
    # Spot-check one patch against direct slicing.
    p = 7
    patch = data[oy[p]:oy[p] + 5, ox[p]:ox[p] + 4, :]
    np.testing.assert_allclose(X[p].reshape(5, 4, 3), np.where(
        mask[oy[p]:oy[p] + 5, ox[p]:ox[p] + 4, :], patch, 0.0))
    # Folding the exact patches back reproduces the data (fully covered).
    recon, counts = fold_patches(X, oy, ox, grid)
    assert (counts > 0).all()
    np.testing.assert_allclose(recon, np.where(mask, data, recon))


def test_unwrap_batch_rejects_float_indices():
    grid = PatchGrid(shape=(10, 10), channels=1, patch_size=4, step=2)
    data = np.zeros((10, 10, 1))
    mask = np.ones((10, 10, 1), dtype=bool)
    with pytest.raises(ValueError, match="integer"):
        unwrap_batch(data, mask, grid, np.array([0.0, 1.0]))


def test_fold_patches_origin_validation():
    # Regression: an ox past the right edge silently wrapped into
    # the next row via flat indices.
    grid = PatchGrid(shape=(4, 5), channels=1, patch_size=2, step=1)
    pred = np.ones((1, 4))
    with pytest.raises(ValueError, match="out of range"):
        fold_patches(pred, np.array([0]), np.array([4]), grid)  # 4+2 > W=5
    with pytest.raises(ValueError, match="out of range"):
        fold_patches(pred, np.array([3]), np.array([0]), grid)  # 3+2 > H=4
    with pytest.raises(ValueError, match="out of range"):
        fold_patches(pred, np.array([-1]), np.array([0]), grid)
    with pytest.raises(ValueError, match="integer"):
        fold_patches(pred, np.array([0.0]), np.array([0.0]), grid)
    # Valid corner origin still works.
    _recon, counts = fold_patches(pred, np.array([2]), np.array([3]), grid)
    assert counts[2:4, 3:5].min() == 1


def test_grid_validation():
    with pytest.raises(ValueError):
        PatchGrid(shape=(8, 8), patch_size=4, step=5)  # step > patch
    grid = PatchGrid(shape=(8, 9), patch_size=4, step=1)
    assert grid.n_patches == 5 * 6
    assert grid.patch_len == 16
