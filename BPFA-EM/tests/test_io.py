import numpy as np
import pytest

from bpfa_em.io import load_data, load_image


def test_npy_and_npz(tmp_path):
    arr = np.arange(12 * 10, dtype=np.float32).reshape(12, 10)
    p = tmp_path / "a.npy"
    np.save(p, arr)
    np.testing.assert_array_equal(load_image(p), arr)
    p2 = tmp_path / "b.npz"
    np.savez(p2, data=arr)
    np.testing.assert_array_equal(load_image(p2), arr)
    out, info = load_data(p)
    assert out.shape == arr.shape and info["format"] == "npy"


def test_png_roundtrip(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    arr = (np.linspace(0, 255, 20 * 16).reshape(16, 20)).astype(np.uint8)
    p = tmp_path / "a.png"
    Image.fromarray(arr, mode="L").save(p)
    loaded = load_image(p)
    assert loaded.shape == (16, 20)
    np.testing.assert_allclose(loaded, arr.astype(np.float32), atol=1)

    rgb = np.dstack([arr, arr // 2, 255 - arr])
    p2 = tmp_path / "c.png"
    Image.fromarray(rgb, mode="RGB").save(p2)
    loaded_rgb = load_image(p2)
    assert loaded_rgb.shape == (16, 20, 3)


def test_tiff_roundtrip(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    arr = (np.arange(16 * 20) % 60000).astype(np.uint16).reshape(16, 20)
    p = tmp_path / "a.tiff"
    tifffile.imwrite(p, arr)
    loaded = load_image(p)
    np.testing.assert_array_equal(loaded, arr.astype(np.float32))
