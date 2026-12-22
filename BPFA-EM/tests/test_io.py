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


def test_npy_cube_channels_preserved(tmp_path):
    # Regression: (H, W, C) arrays must come back as stored for any C,
    # not be mistaken for a page stack (which returned arr[0]).
    for c in (2, 4, 5):
        arr = np.arange(12 * 10 * c, dtype=np.float32).reshape(12, 10, c)
        p = tmp_path / f"cube{c}.npy"
        np.save(p, arr)
        np.testing.assert_array_equal(load_image(p), arr)
        p2 = tmp_path / f"cube{c}.npz"
        np.savez(p2, data=arr)
        np.testing.assert_array_equal(load_image(p2), arr)


def test_multipage_tiff_page_selection(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    frames = [
        Image.fromarray(np.full((16, 20), v, dtype=np.uint8), mode="L")
        for v in (10, 20, 30)
    ]
    p = tmp_path / "stack.tiff"
    frames[0].save(p, save_all=True, append_images=frames[1:])
    for page, value in enumerate((10, 20, 30)):
        loaded = load_image(p, page=page)
        assert loaded.shape == (16, 20)
        np.testing.assert_array_equal(loaded, np.full((16, 20), value, dtype=np.float32))


def test_load_image_page_validation(tmp_path):
    # Negative pages are rejected for every format; out-of-range
    # pages on array data raise instead of silently returning page 0.
    arr2d = np.arange(12 * 10, dtype=np.float32).reshape(12, 10)
    p = tmp_path / "a.npy"
    np.save(p, arr2d)
    for bad in (-1, 5):
        with pytest.raises(ValueError, match="page"):
            load_image(p, page=bad)

    Image = pytest.importorskip("PIL.Image")
    png = tmp_path / "a.png"
    Image.fromarray(arr2d.astype(np.uint8), mode="L").save(png)
    with pytest.raises(ValueError, match="page must be >= 0"):
        load_image(png, page=-1)

    # Explicit nonzero page on a stacked array still selects a frame.
    stack = np.stack([np.full((8, 9), v, dtype=np.float32) for v in (1, 2, 3)])
    ps = tmp_path / "stack.npy"
    np.save(ps, stack)
    np.testing.assert_array_equal(load_image(ps, page=1), stack[1])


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


def test_load_image_page_type_validation(tmp_path):
    # page must be a real int: floats/strings/bools are rejected
    # with TypeError instead of misleading out-of-range errors.
    p = tmp_path / "a.npy"
    np.save(p, np.zeros((8, 8), dtype=np.float32))
    for bad in (1.5, "1", True):
        with pytest.raises(TypeError):
            load_image(p, page=bad)


def test_normalise_channels_rejects_floats():
    from bpfa_em.io import _normalise_channels

    with pytest.raises(TypeError):
        _normalise_channels([1.9], 10)
    with pytest.raises(TypeError):
        _normalise_channels([True], 10)
    assert _normalise_channels([3, 1], 10) == [1, 3]


def test_tiff_roundtrip(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    arr = (np.arange(16 * 20) % 60000).astype(np.uint16).reshape(16, 20)
    p = tmp_path / "a.tiff"
    tifffile.imwrite(p, arr)
    loaded = load_image(p)
    np.testing.assert_array_equal(loaded, arr.astype(np.float32))
