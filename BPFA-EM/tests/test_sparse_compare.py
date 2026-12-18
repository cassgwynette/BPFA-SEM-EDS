"""Tests for the sparse-sampling comparison sweep (metrics, masks, CLI)."""

import json

import numpy as np
import pytest
from test_h5oina import make_h5oina

from bpfa_em import make_random_mask, psnr, run_sparse_sampling_sweep, ssim
from bpfa_em.cli import main as cli_main
from bpfa_em.sparse_compare import _crop_electron_like

SMALL_PARAMS = dict(K=16, patch_size=4, step=2, batch_size=64, n_epochs=1)


def _synthetic_image():
    yy, xx = np.mgrid[0:32, 0:32]
    return (120 + 40 * np.sin(xx / 4.0) * np.cos(yy / 5.0)).astype(np.float32)


# -- metrics ---------------------------------------------------------------

def test_psnr_ssim_exact_and_noisy():
    rng = np.random.default_rng(0)
    ref = rng.random((32, 32)) * 100
    assert psnr(ref, ref) == float("inf")
    assert ssim(ref, ref) == pytest.approx(1.0, abs=1e-9)
    noisy = ref + rng.normal(0, 3, ref.shape)
    assert np.isfinite(psnr(ref, noisy))
    assert 0.0 < ssim(ref, noisy) < 1.0


def test_ssim_matches_skimage():
    skimage = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(1)
    ref = rng.random((64, 64)) * 100
    est = ref + rng.normal(0, 5, ref.shape)
    mine = ssim(ref, est)
    theirs = skimage.structural_similarity(ref, est, data_range=float(np.ptp(ref)))
    assert mine == pytest.approx(theirs, abs=0.02)


def test_ssim_multichannel_is_channel_mean():
    rng = np.random.default_rng(2)
    ref = rng.random((24, 24, 3)) * 10
    est = ref + rng.normal(0, 0.5, ref.shape)
    per_channel = [ssim(ref[:, :, c], est[:, :, c]) for c in range(3)]
    assert ssim(ref, est) == pytest.approx(float(np.mean(per_channel)))


# -- masks -----------------------------------------------------------------

def test_make_random_mask_exact_spatial():
    rng = np.random.default_rng(0)
    mask = make_random_mask((20, 30, 4), 0.1, "spatial", rng)
    assert mask.shape == (20, 30, 4)
    assert int(mask.sum()) == 4 * round(0.1 * 600)
    # shared across channels
    assert np.all(mask == mask[:, :, :1])


def test_make_random_mask_independent_and_voxel():
    rng = np.random.default_rng(0)
    indep = make_random_mask((20, 30, 3), 0.2, "spatial-independent", rng)
    for c in range(3):
        assert int(indep[:, :, c].sum()) == round(0.2 * 600)
    voxel = make_random_mask((40, 40, 2), 0.3, "voxel", rng)
    assert voxel.mean() == pytest.approx(0.3, abs=0.03)
    assert make_random_mask((10, 10), 0.5, "spatial", rng).shape == (10, 10)
    with pytest.raises(ValueError):
        make_random_mask((10, 10), 1.5, "spatial", rng)


# -- sweep -----------------------------------------------------------------

def test_run_sweep_image():
    img = _synthetic_image()
    results = run_sparse_sampling_sweep(
        img, [0.1, 0.3], seed=0, model_params=SMALL_PARAMS)
    assert [r.fraction for r in results] == [0.1, 0.3]
    for r in results:
        assert r.reconstruction.shape == img.shape
        assert np.all(np.isfinite(r.reconstruction))
        assert r.actual_fraction == pytest.approx(r.fraction, abs=0.01)
        # sparse sample is the image where observed, 0 elsewhere
        ref = np.where(r.mask, img, 0.0)
        np.testing.assert_allclose(r.sparse, ref, rtol=1e-6)


def test_crop_electron_like():
    electron = np.arange(20 * 24).reshape(20, 24)
    full = (10, 12)  # 2x electron resolution
    cropped = _crop_electron_like(electron, full, 5)  # 5x5 EDS -> 10x10 electron
    assert cropped.shape == (10, 10)
    np.testing.assert_array_equal(cropped, electron[:10, :10])


# -- CLI end to end ---------------------------------------------------------

def test_cli_sparse_compare_image(tmp_path, capsys):
    p = tmp_path / "img.npy"
    np.save(p, _synthetic_image())
    fig = tmp_path / "fig.png"
    rc = cli_main([
        "sparse-compare", str(p), "--fractions", "0.1", "0.3",
        "--patch-size", "4", "--step", "2", "--K", "16", "--epochs", "1",
        "--batch-size", "64", "--output", str(fig),
        "--save-arrays",
    ])
    assert rc == 0
    assert fig.exists() and fig.stat().st_size > 0
    out = capsys.readouterr().out
    assert "SSIM" in out
    summary = json.loads((tmp_path / "img_sparse_sampling_summary.json").read_text())
    assert [pf["fraction"] for pf in summary["per_fraction"]] == [0.1, 0.3]
    assert all(np.isfinite(pf["ssim_reconstruction"])
               for pf in summary["per_fraction"])
    arrays = tmp_path / "img_sparse_sampling_maps.npz"
    assert arrays.exists()
    with np.load(arrays) as z:
        assert z["orig"].shape == (32, 32)
        assert "rec_0.10" in z and "sparse_0.30" in z


def test_cli_sparse_compare_h5oina(tmp_path, capsys):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    fig = tmp_path / "eds.png"
    rc = cli_main([
        "sparse-compare", str(p), "--elements", "Si", "O",
        "--fractions", "0.1", "0.3",
        "--patch-size", "4", "--step", "2", "--K", "16", "--epochs", "1",
        "--batch-size", "64", "--output", str(fig),
    ])
    assert rc == 0
    assert fig.exists() and fig.stat().st_size > 0
    summary = json.loads((tmp_path / "m_sparse_sampling_summary.json").read_text())
    assert summary["has_electron_image"] is True
    assert summary["element_symbols"] == ["Si", "O"]
    pf = summary["per_fraction"][0]
    assert set(pf["elements"]) == {"Si", "O"}
    metric = pf["elements"]["Si"]["reconstruction"]
    assert np.isfinite(metric["psnr"]) and np.isfinite(metric["ssim"])
    assert "Si" in capsys.readouterr().out
