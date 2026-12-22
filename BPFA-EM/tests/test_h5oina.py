"""Synthetic .h5oina writer mimicking the real Oxford layout (see
BPFA-python/OIread.py): slice "1"/EDS/{Header,Data/Spectrum,...}."""
import numpy as np
import pytest
from bpfa_em.elements import channel_windows
from bpfa_em.io import EDSCube, h5oina_info, load_h5oina, load_h5oina_electron_image

import h5py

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
    # Centre energy of channel 180 (not its low edge).
    assert cube.energies_kev[0] == pytest.approx((START_EV + 180.5 * WIDTH_EV) / 1000)


def test_spectrum_file_requires_selection(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    with pytest.raises(ValueError, match="refusing to load"):
        load_h5oina(p)


def test_channel_windows_upper_edge_excluded():
    # Channel 179 starts exactly at Si+50 eV (1.79 keV) and must not
    # be included; channel 169 starts exactly at the lower edge
    # (1.69 keV) and must be.
    w = channel_windows(start_kev=0.0, width_kev=0.01, n_channels=1000, tokens=["Si"])
    assert w["Si"] == list(range(169, 179))


def test_element_windows_metadata_number_channels_none():
    # Regression: metadata present-but-None crashed int(None).
    cube = EDSCube(
        data=np.ones((4, 4, 1), dtype=np.float32),
        channel_indices=np.array([180]),
        channel_width_kev=WIDTH_EV / 1000,
        start_kev=START_EV / 1000,
        metadata={"number_channels": None},
    )
    assert cube.element_windows(["Si"]) == {"Si": [0]}


def _make_slice_file(path, slice_names):
    """File with the given slice groups, each with a minimal EDS group."""
    with h5py.File(path, "w") as f:
        for name in slice_names:
            eds = f.create_group(f"{name}/EDS")
            hdr = eds.create_group("Header")
            _scalar_ds(hdr, "X Cells", NX)
            _scalar_ds(hdr, "Y Cells", NY)
            _scalar_ds(hdr, "Start Channel", START_EV)
            _scalar_ds(hdr, "Channel Width", WIDTH_EV)
            _scalar_ds(hdr, "Number Channels", NCHAN)
            eds.create_group("Data")


def test_missing_slice_raises_instead_of_fallback(tmp_path):
    # Explicitly requested missing slice: error listing available
    # slices, not silent loading of a different slice.
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    with pytest.raises(KeyError, match="not found"):
        load_h5oina(p, slice_name="99", channels=[180])

    # Default "1" with several slices and no "1" is ambiguous: error.
    p2 = tmp_path / "multi.h5oina"
    _make_slice_file(p2, ["A", "B"])
    with pytest.raises(KeyError, match="available slices"):
        h5oina_info(p2)
    assert h5oina_info(p2, slice_name="B")["slice"] == "B"

    # Default "1" with exactly one slice group still falls back.
    p3 = tmp_path / "single.h5oina"
    _make_slice_file(p3, ["OnlySlice"])
    assert h5oina_info(p3)["slice"] == "OnlySlice"


def test_no_slice_groups_raises_keyerror(tmp_path):
    # Regression: bare StopIteration from next(...) on a group-less file.
    p = tmp_path / "nogroup.h5oina"
    with h5py.File(p, "w") as f:
        f.create_dataset("foo", data=np.array([1]))
    with pytest.raises(KeyError, match="No slice groups"):
        h5oina_info(p)


def test_electron_image_2d_orientation(tmp_path):
    # Regression: a 2-D dataset stored (X, Y) was flattened/reshaped
    # to (Y, X), scrambling it (equal to neither stored nor transpose).
    for stored_shape, header_xy in [((24, 20), (24, 20)), ((20, 24), (24, 20))]:
        p = tmp_path / f"e{stored_shape[0]}x{stored_shape[1]}.h5oina"
        with h5py.File(p, "w") as f:
            eds = f.create_group("1/EDS")
            hdr = eds.create_group("Header")
            _scalar_ds(hdr, "X Cells", NX)
            _scalar_ds(hdr, "Y Cells", NY)
            _scalar_ds(hdr, "Start Channel", START_EV)
            _scalar_ds(hdr, "Channel Width", WIDTH_EV)
            _scalar_ds(hdr, "Number Channels", NCHAN)
            eds.create_group("Data")
            elec = f.create_group("1/Electron Image")
            ehdr = elec.create_group("Header")
            _scalar_ds(ehdr, "X Cells", header_xy[0])
            _scalar_ds(ehdr, "Y Cells", header_xy[1])
            stored = np.arange(24 * 20, dtype=np.int16).reshape(stored_shape)
            elec.create_group("Data").create_dataset("BSE", data=stored)
        img = load_h5oina_electron_image(p)
        assert img.shape == (20, 24)
        np.testing.assert_array_equal(img, stored.T if stored_shape == (24, 20) else stored)


def test_electron_image(tmp_path):
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    img = load_h5oina_electron_image(p)
    assert img.shape == (20, 24)


def test_channel_windows_unions_line_families():
    # Regression: "Fe:K" + "Fe:L" must union under one symbol key,
    # not overwrite each other.  (1000 channels so both Fe lines,
    # 0.705 and 6.399 keV, are in range at 10 eV/channel.)
    kw = {"start_kev": 0.0, "width_kev": WIDTH_EV / 1000, "n_channels": 1000}
    both = channel_windows(tokens=["Fe:K", "Fe:L"], **kw)
    only_k = channel_windows(tokens=["Fe:K"], **kw)["Fe"]
    only_l = channel_windows(tokens=["Fe:L"], **kw)["Fe"]
    assert both["Fe"] == sorted(set(only_k) | set(only_l))
    assert set(only_k) <= set(both["Fe"]) and set(only_l) <= set(both["Fe"])
    # Reversed token order gives the same union.
    rev = channel_windows(tokens=["Fe:L", "Fe:K"], **kw)
    assert rev == both
    # A repeated identical token does not duplicate channels.
    dup = channel_windows(tokens=["Fe:K", "Fe:K"], **kw)
    assert dup["Fe"] == only_k


def test_load_by_both_families(tmp_path):
    # Spectrum extraction with elements=["Fe:K", "Fe:L"] keeps both
    # windows' channels in the cube.  Wide calibration (1024 ch) so
    # the Fe K window is in range.
    nchan = 1024
    rng = np.random.default_rng(0)
    spectrum = rng.integers(0, 5, size=(NX * NY, nchan)).astype(np.int16)
    p = tmp_path / "wide.h5oina"
    with h5py.File(p, "w") as f:
        eds = f.create_group("1/EDS")
        hdr = eds.create_group("Header")
        _scalar_ds(hdr, "X Cells", NX)
        _scalar_ds(hdr, "Y Cells", NY)
        _scalar_ds(hdr, "Start Channel", START_EV)
        _scalar_ds(hdr, "Channel Width", WIDTH_EV)
        _scalar_ds(hdr, "Number Channels", nchan)
        eds.create_group("Data").create_dataset("Spectrum", data=spectrum)
    cube = load_h5oina(p, elements=["Fe:K", "Fe:L"])
    kw = {"start_kev": START_EV / 1000, "width_kev": WIDTH_EV / 1000, "n_channels": nchan}
    wk = channel_windows(tokens=["Fe:K"], **kw)["Fe"]
    wl = channel_windows(tokens=["Fe:L"], **kw)["Fe"]
    union = sorted(set(wk) | set(wl))
    assert sorted(cube.channel_indices.tolist()) == union
    np.testing.assert_array_equal(
        cube.data, spectrum.reshape(NY, NX, nchan)[:, :, union])


def _make_duplicate_wi_file(path):
    """WI-only file whose element Fe has both a K and an L map."""
    with h5py.File(path, "w") as f:
        eds = f.create_group("1/EDS")
        hdr = eds.create_group("Header")
        _scalar_ds(hdr, "X Cells", NX)
        _scalar_ds(hdr, "Y Cells", NY)
        _scalar_ds(hdr, "Start Channel", START_EV)
        _scalar_ds(hdr, "Channel Width", WIDTH_EV)
        _scalar_ds(hdr, "Number Channels", NCHAN)
        data = eds.create_group("Data")
        wi = data.create_group("Window Integral")
        ds = wi.create_dataset("Fe Ka1", data=np.full(NX * NY, 1.0, dtype=np.float32))
        ds.attrs["X-ray Line"] = "Fe Kα1"
        ds = wi.create_dataset("Fe La1", data=np.full(NX * NY, 2.0, dtype=np.float32))
        ds.attrs["X-ray Line"] = "Fe Lα1"


def test_window_integral_duplicate_element_families(tmp_path):
    # Regression: K and L maps of the same element must both survive.
    p = tmp_path / "dup.h5oina"
    _make_duplicate_wi_file(p)

    info = h5oina_info(p)
    assert set(info["window_integral_elements"]) == {"Fe"}
    assert "Kα" in info["window_integral_elements"]["Fe"]
    assert "Lα" in info["window_integral_elements"]["Fe"]

    cube = load_h5oina(p)  # all maps: both Fe lines are channels
    assert cube.shape == (NY, NX, 2)
    assert cube.window_elements == ["Fe", "Fe"]
    assert sorted(float(v) for v in cube.data[0, 0]) == [1.0, 2.0]

    # Family-specific selection picks exactly that line's map.
    k_only = load_h5oina(p, elements=["Fe:K"])
    assert k_only.shape == (NY, NX, 1)
    np.testing.assert_array_equal(k_only.data[:, :, 0], np.ones((NY, NX), dtype=np.float32))
    l_only = load_h5oina(p, elements=["Fe:L"])
    assert l_only.shape == (NY, NX, 1)
    np.testing.assert_array_equal(l_only.data[:, :, 0], np.full((NY, NX), 2.0, dtype=np.float32))

    # Bare element token integrates/sums both lines; family tokens
    # integrate only their own line.
    np.testing.assert_array_equal(
        cube.integrate_maps(["Fe"])["Fe"], np.full((NY, NX), 3.0, dtype=np.float32))
    np.testing.assert_array_equal(
        cube.integrate_maps(["Fe:K"])["Fe"], np.ones((NY, NX), dtype=np.float32))
    np.testing.assert_array_equal(
        cube.integrate_maps(["Fe:L"])["Fe"], np.full((NY, NX), 2.0, dtype=np.float32))
    # K+L requested together on the all-maps cube also sums both.
    np.testing.assert_array_equal(
        cube.integrate_maps(["Fe:K", "Fe:L"])["Fe"],
        np.full((NY, NX), 3.0, dtype=np.float32))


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


def test_crop_validation(tmp_path):
    # Regression: negative/empty crops are clear ValueErrors on both
    # the Spectrum and Window-Integral paths (previously negative
    # stops were silently reinterpreted or crashed with reshape /
    # negative-dimension errors), and oversized stops clip
    # consistently instead of crashing only on the Spectrum path.
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    pw = tmp_path / "w.h5oina"
    make_h5oina(pw, with_spectrum=False)
    bad_crops = [
        -5, 0,
        ((-1, 5), (0, 5)),
        ((0, 5), (3, 3)),
        ((5, 5), (0, 5)),
        ((20, 30), (0, 5)),
    ]
    for bad in bad_crops:
        with pytest.raises(ValueError):
            load_h5oina(p, channels=[180], crop=bad)
        with pytest.raises(ValueError):
            load_h5oina(pw, crop=bad)
    # Oversized stops clip to the image on both paths.
    assert load_h5oina(p, channels=[180], crop=((0, 9999), (0, 9999))).shape == (NY, NX, 1)
    assert load_h5oina(pw, crop=((0, 9999), (0, 9999))).shape == (NY, NX, 3)
    assert load_h5oina(p, channels=[180], crop=9999).shape == (NY, NX, 1)
    assert load_h5oina(p, channels=[180], crop=((2, 9999), (3, 9999))).shape == (NY - 2, NX - 3, 1)


def test_no_spectrum_no_window_integral_raises(tmp_path):
    # Regression: such a file returned an empty (…, 0) cube instead
    # of an error.
    p = tmp_path / "empty.h5oina"
    with h5py.File(p, "w") as f:
        eds = f.create_group("1/EDS")
        hdr = eds.create_group("Header")
        _scalar_ds(hdr, "X Cells", NX)
        _scalar_ds(hdr, "Y Cells", NY)
        _scalar_ds(hdr, "Start Channel", START_EV)
        _scalar_ds(hdr, "Channel Width", WIDTH_EV)
        _scalar_ds(hdr, "Number Channels", NCHAN)
        eds.create_group("Data")
    with pytest.raises(ValueError, match="neither a Spectrum dataset nor Window Integral"):
        load_h5oina(p)
    with pytest.raises(ValueError, match="neither a Spectrum dataset nor Window Integral"):
        load_h5oina(p, elements=["Si"])


def test_empty_element_and_channel_selection_raises(tmp_path):
    # Regression: elements=[]/channels=[] silently returned (..., 0) cubes.
    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    with pytest.raises(ValueError, match="at least one"):
        load_h5oina(p, elements=[])
    with pytest.raises(ValueError, match="empty channel selection"):
        load_h5oina(p, channels=[])
    pw = tmp_path / "w.h5oina"
    make_h5oina(pw, with_spectrum=False)
    with pytest.raises(ValueError, match="at least one"):
        load_h5oina(pw, elements=[])


def test_element_string_token_and_family_validation(tmp_path):
    from bpfa_em.elements import element_energy

    p = tmp_path / "m.h5oina"
    make_h5oina(p)
    # A bare string is one token, not an iterable of characters.
    assert load_h5oina(p, elements="Si").shape == load_h5oina(p, elements=["Si"]).shape
    w = channel_windows(start_kev=0.0, width_kev=0.01, n_channels=1000, tokens="Si")
    assert w["Si"] == list(range(169, 179))
    # Invalid explicit family must raise, not fall back to K energy.
    with pytest.raises(ValueError, match="line family"):
        element_energy("Fe", "M")
    assert element_energy("Fe", "l") == element_energy("Fe", "L")


def test_element_windows_without_start_kev_raises_valueerror():
    # Regression: start_kev=None crashed with TypeError float(None).
    cube = EDSCube(
        data=np.ones((4, 4, 1), dtype=np.float32),
        channel_indices=np.array([180]),
        channel_width_kev=WIDTH_EV / 1000,
        start_kev=None,
    )
    with pytest.raises(ValueError, match="no spectrum channel mapping"):
        cube.element_windows(["Si"])
