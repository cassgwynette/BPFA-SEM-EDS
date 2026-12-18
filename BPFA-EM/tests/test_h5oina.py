"""Synthetic .h5oina writer mimicking the real Oxford layout (see
BPFA-python/OIread.py): slice "1"/EDS/{Header,Data/Spectrum,...}."""
import h5py
import numpy as np
import pytest

from bpfa_em.elements import channel_windows
from bpfa_em.io import h5oina_info, load_h5oina, load_h5oina_electron_image

NX, NY, NCHAN = 12, 10, 256
START_EV, WIDTH_EV = -96.0, 10.0


def _scalar_ds(group, name, value):
    group.create_dataset(name, data=np.asarray([value]))


def make_h5oina(path, *, with_spectrum=True):
    rng = np.random.default_rng(0)
    spectrum = rng.integers(0, 5, size=(NX * NY, NCHAN)).astype(np.int16)
    with h5py.File(path, "w") as f:
        eds = f.create_group("1/EDS")
        hdr = eds.create_group("Header")
        _scalar_ds(hdr, "X Cells", NX)
        _scalar_ds(hdr, "Y Cells", NY)
        _scalar_ds(hdr, "Start Channel", START_EV)
        _scalar_ds(hdr, "Channel Width", WIDTH_EV)
        _scalar_ds(hdr, "Number Channels", NCHAN)
        _scalar_ds(hdr, "Beam Voltage", np.float32(10.0))
        data = eds.create_group("Data")
        if with_spectrum:
            data.create_dataset("Spectrum", data=spectrum)
        wi = data.create_group("Window Integral")
        for sym, line in [("Si", "Si Kα1"), ("O", "O Kα1"), ("C", "C Kα1,2")]:
            ds = wi.create_dataset(f"{sym} Ka1", data=rng.random(NX * NY).astype(np.float32))
            ds.attrs["X-ray Line"] = line
        elec = f.create_group("1/Electron Image")
        ehdr = elec.create_group("Header")
        _scalar_ds(ehdr, "X Cells", 24)
        _scalar_ds(ehdr, "Y Cells", 20)
        elec.create_group("Data/BSE").create_dataset(
            "Electron Image 1", data=rng.integers(0, 100, size=24 * 20).astype(np.int16)
        )
    return spectrum


def test_info(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    info = h5oina_info(p)
    assert info["navigation_shape"] == (NY, NX)
    assert info["number_channels"] == NCHAN
    assert info["spectrum_shape"] == (NX * NY, NCHAN)
    assert set(info["window_integral_elements"]) == {"Si", "O", "C"}


def test_load_by_elements(tmp_path):
    p = tmp_path / "m.h5oina"
    spectrum = make_h5oina(p)
    cube = load_h5oina(p, elements=["Si", "O"])
    windows = channel_windows(start_kev=START_EV / 1000, width_kev=WIDTH_EV / 1000,
                               n_channels=NCHAN, tokens=["Si", "O"])
    union = sorted({c for ch in windows.values() for c in ch})
    assert cube.shape == (NY, NX, len(union))
    np.testing.assert_array_equal(cube.channel_indices, union)
    expected = spectrum.reshape(NY, NX, NCHAN)[:, :, union]
    np.testing.assert_array_equal(cube.data, expected)
    # element_windows maps to cube-local positions
    pos = cube.element_windows(["Si"])
    si_global = windows["Si"]
    assert [union[i] for i in pos["Si"]] == si_global
    maps = cube.integrate_maps(["Si"])
    np.testing.assert_array_equal(maps["Si"], expected[:, :, pos["Si"]].sum(axis=2))


def test_load_by_channels_and_crop(tmp_path):
    p = tmp_path / "m.h5oina"
    spectrum = make_h5oina(p)
    cube = load_h5oina(p, channels=slice(180, 190), crop=((2, 5), (3, 9)))
    assert cube.shape == (3, 6, 10)
    expected = spectrum.reshape(NY, NX, NCHAN)[2:5, 3:9, 180:190]
    np.testing.assert_array_equal(cube.data, expected)
    assert cube.energies_kev[0] == pytest.approx((START_EV + 180 * WIDTH_EV) / 1000)


def test_spectrum_file_requires_selection(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    with pytest.raises(ValueError, match="refusing to load"):
        load_h5oina(p)


def test_electron_image(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    img = load_h5oina_electron_image(p)
    assert img.shape == (20, 24)


def test_window_integral_only_file(tmp_path):
    p = tmp_path / "w.h5oina"
    make_h5oina(p, with_spectrum=False)
    cube = load_h5oina(p)  # all maps, Z order
    assert cube.window_elements == ["C", "O", "Si"]
    assert cube.shape == (NY, NX, 3)
    si = load_h5oina(p, elements=["Si"])
    assert si.shape == (NY, NX, 1)
    maps = cube.integrate_maps(["O"])
    np.testing.assert_array_equal(maps["O"], cube.data[:, :, 1])
    with pytest.raises(ValueError):
        load_h5oina(p, channels=[1, 2])
