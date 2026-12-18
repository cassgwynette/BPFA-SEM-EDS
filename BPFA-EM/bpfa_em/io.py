"""Input readers: 2-D images (TIFF/PNG/...) and Oxford ``.h5oina`` EDS files.

``.h5oina`` support is a lightweight, HyperSpy-free reader modelled on
``BPFA-python/OIread.py`` in this repository: it locates the EDS group
under a slice, reads the header calibration (``X/Y Cells``,
``Start Channel``/``Channel Width`` in eV, ``Number Channels``), and
extracts the spectrum cube.  Two file flavours exist in the wild and
both are handled:

* with a ``Spectrum`` dataset ``(n_pixels, n_channels)`` — a full
  spectral cube.  Such files can be enormous (2048x1536x1024), so
  :func:`load_h5oina` **never** materialises the whole cube unless
  explicitly asked: give ``elements=...`` (union of the element
  energy windows) or ``channels=...`` (indices / slice), and only
  those channels are read (in row blocks, optionally cropped).
* without ``Spectrum`` (e.g. montaged maps) — only ``Window
  Integral`` per-element maps exist; those become the cube channels.

2-D images are read with Pillow (TIFF/PNG/JPEG/BMP/GIF/WebP/PGM/
PPM/...) with tifffile as fallback (16-bit/multi-page TIFF), plus
``.npy``/``.npz`` arrays.  Pillow/tifffile are optional dependencies
(the ``images`` extra); a clear error is raised if neither is present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .elements import (
    ATOMIC_NUMBER,
    channel_windows,
    element_energy,
    line_family_from_line,
    parse_element_token,
)

__all__ = [
    "EDSCube",
    "h5oina_info",
    "load_data",
    "load_h5oina",
    "load_h5oina_electron_image",
    "load_image",
]

_IMAGE_SUFFIXES = {
    ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp",
    ".pgm", ".ppm", ".pnm",
}


def _require_h5py():
    try:
        import h5py  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without h5py
        raise ImportError(
            "h5py is required to read .h5oina files; install with "
            "`pip install bpfa-em` (h5py is a core dependency)."
        ) from exc
    return h5py


def _scalar(obj, default=None):
    """Extract a Python scalar from an h5py dataset/attribute/value."""
    if obj is None:
        return default
    h5py = _require_h5py()
    if isinstance(obj, h5py.Dataset):
        arr = np.asarray(obj[()])
    else:
        arr = np.asarray(obj)
    if arr.size == 0:
        return default
    val = arr.reshape(-1)[0]
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def _find_eds_group(h5file, h5py, slice_name: str = "1"):
    """Locate ``(slice_name, EDS group)``; handles ``EDS``/``EDS1``/..."""
    if slice_name not in h5file:
        if "Index" in h5file:
            idx = np.asarray(h5file["Index"][()]).reshape(-1)
            first = idx[0] if idx.size else slice_name
            slice_name = first.decode() if isinstance(first, bytes) else str(first)
        else:
            slice_name = next(
                k for k, v in h5file.items() if isinstance(v, h5py.Group)
            )
    slice_grp = h5file[slice_name]
    for key, obj in slice_grp.items():
        if isinstance(obj, h5py.Group) and key.startswith("EDS"):
            return slice_name, obj
    raise KeyError(f"No EDS group found under slice {slice_name!r} in {h5file.filename}.")


def _find_spectral_dataset(data_grp, h5py, n_pixels: int):
    preferred = ("Spectrum", "Spectra", "Counts", "EDS Data", "Raw Data", "Data")
    candidates = []
    for name, obj in data_grp.items():
        if isinstance(obj, h5py.Dataset) and obj.ndim >= 2 and obj.shape[0] == n_pixels:
            candidates.append((name, obj))
    if not candidates:
        return None
    for pref in preferred:
        for name, ds in candidates:
            if pref.lower() in name.lower():
                return ds
    return max(candidates, key=lambda item: int(np.prod(item[1].shape[1:])))[1]


def _window_integral_info(data_grp, h5py):
    """``{symbol: {"line": str, "dataset": ds}}`` from Window Integral maps."""
    out = {}
    wi = data_grp.get("Window Integral") if hasattr(data_grp, "get") else None
    if wi is None or not isinstance(wi, h5py.Group):
        return out
    for name, ds in wi.items():
        if not isinstance(ds, h5py.Dataset):
            continue
        match = re.match(r"([A-Z][a-z]?)", name)
        if not match:
            continue
        symbol = match.group(1)
        line = ds.attrs.get("X-ray Line")
        out[symbol] = {
            "line": str(line) if line is not None else name,
            "dataset": ds,
            "atomic_number": int(_scalar(ds.attrs.get("Atomic Number"), ATOMIC_NUMBER.get(symbol, 999))),
        }
    return out


@dataclass
class EDSCube:
    """An extracted EDS data cube plus its calibration.

    ``data`` is ``(Y, X, E)`` float32 counts.  For spectrum files
    ``channel_indices`` holds the global spectrum channel of each
    cube channel and ``energies_kev`` their centre energies; for
    window-integral-only files each channel is one element's map
    (``window_elements`` lists them, in channel order).
    """

    data: np.ndarray
    energies_kev: np.ndarray | None = None
    channel_indices: np.ndarray | None = None
    window_elements: list | None = None
    elements_available: dict = field(default_factory=dict)
    channel_width_kev: float | None = None
    start_kev: float | None = None
    source_path: str | None = None
    slice_name: str = "1"
    metadata: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]

    def element_windows(self, tokens, half_width_kev: float = 0.05) -> dict[str, list[int]]:
        """Channel *positions in this cube* per element token.

        For window-integral cubes this is one position per element;
        for extracted spectrum cubes it intersects the requested
        energy windows with ``channel_indices``.
        """
        tokens = list(tokens)
        if self.window_elements is not None:
            out = {}
            for token in tokens:
                symbol, _fam = parse_element_token(token)
                if symbol not in self.window_elements:
                    raise ValueError(
                        f"element {symbol!r} not in window-integral cube "
                        f"(available: {self.window_elements})."
                    )
                out[symbol] = [self.window_elements.index(symbol)]
            return out
        if self.channel_indices is None or self.channel_width_kev is None:
            raise ValueError("this cube has no spectrum channel mapping.")
        n_global = int(self.channel_indices.max()) + 1 if self.channel_indices.size else 0
        # n_global is a lower bound only if the last channel was kept;
        # channel_windows needs the true total.  Prefer the stored total.
        n_global = int(self.metadata.get("number_channels", n_global))
        global_windows = channel_windows(
            start_kev=float(self.start_kev), width_kev=float(self.channel_width_kev),
            n_channels=n_global, tokens=tokens, half_width_kev=half_width_kev,
        )
        pos_of = {int(c): i for i, c in enumerate(self.channel_indices)}
        out = {}
        for symbol, chans in global_windows.items():
            positions = [pos_of[c] for c in chans if c in pos_of]
            if not positions:
                raise ValueError(
                    f"element {symbol!r} window channels {chans} were not "
                    "extracted into this cube; reload with elements= including it."
                )
            out[symbol] = positions
        return out

    def integrate_maps(self, tokens, half_width_kev: float = 0.05) -> dict[str, np.ndarray]:
        """Sum this cube over each element's channels -> 2-D maps."""
        windows = self.element_windows(tokens, half_width_kev=half_width_kev)
        return {el: self.data[:, :, idx].sum(axis=2) for el, idx in windows.items()}


def _normalise_channels(channels, n_channels: int) -> list[int]:
    if isinstance(channels, slice):
        return list(range(*channels.indices(n_channels)))
    if isinstance(channels, (int, np.integer)):
        chans = [int(channels)]
    else:
        chans = [int(c) for c in channels]
    for c in chans:
        if not 0 <= c < n_channels:
            raise ValueError(f"channel {c} out of range [0, {n_channels}).")
    return sorted(set(chans))


def _crop_slice(crop, ny: int, nx: int) -> tuple[slice, slice]:
    if crop is None:
        return slice(0, ny), slice(0, nx)
    if isinstance(crop, (int, np.integer)):  # square top-left crop
        n = int(crop)
        return slice(0, min(n, ny)), slice(0, min(n, nx))
    (y0, y1), (x0, x1) = crop
    return slice(int(y0), int(y1)), slice(int(x0), int(x1))


def load_h5oina(
    path,
    *,
    slice_name: str = "1",
    channels=None,
    elements=None,
    half_width_kev: float = 0.05,
    crop=None,
) -> EDSCube:
    """Extract an EDS cube from an Oxford Instruments ``.h5oina`` file.

    Parameters
    ----------
    channels:
        Spectrum channel indices (list) or ``slice`` to extract.
        Mutually exclusive with ``elements``.
    elements:
        Element tokens (``"Si"``, ``"Fe:L"``, ...) — the union of
        their ``±half_width_kev`` windows is extracted.
        For spectrum files at least one of ``channels``/``elements``
        is required (a full cube is refused, see module docstring);
        for window-integral-only files ``elements`` selects maps.
    crop:
        ``None``, a square top-left size ``int``, or
        ``((y0, y1), (x0, x1))``.

    Returns an :class:`EDSCube`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f".h5oina file not found: {path}")
    if channels is not None and elements is not None:
        raise ValueError("give either channels= or elements=, not both.")
    h5py = _require_h5py()
    with h5py.File(path, "r") as f:
        resolved_slice, eds_grp = _find_eds_group(f, h5py, slice_name)
        hdr = eds_grp["Header"]
        data_grp = eds_grp["Data"]
        nx = int(_scalar(hdr.get("X Cells"), 1))
        ny = int(_scalar(hdr.get("Y Cells"), 1))
        start_ev = float(_scalar(hdr.get("Start Channel"), 0.0))
        width_ev = float(_scalar(hdr.get("Channel Width"), 10.0))
        n_chan_hdr = int(_scalar(hdr.get("Number Channels"), 0)) or None
        wi = _window_integral_info(data_grp, h5py)
        spec_ds = _find_spectral_dataset(data_grp, h5py, nx * ny)
        y_sl, x_sl = _crop_slice(crop, ny, nx)
        meta = {
            "x_cells": nx, "y_cells": ny,
            "start_channel_eV": start_ev, "channel_width_eV": width_ev,
            "number_channels": n_chan_hdr,
            "beam_voltage_kV": _scalar(hdr.get("Beam Voltage")),
            "analysis_label": _scalar(hdr.get("Analysis Label")),
        }
        elements_available = {sym: info["line"] for sym, info in wi.items()}

        if spec_ds is None:
            # Window-integral-only file: channels are element maps.
            if channels is not None:
                raise ValueError(
                    "file has no Spectrum dataset (window-integral maps "
                    "only); use elements= to select maps."
                )
            if elements is not None:
                tokens = [parse_element_token(t)[0] for t in elements]
                missing = [t for t in tokens if t not in wi]
                if missing:
                    raise ValueError(
                        f"elements {missing} not in Window Integral "
                        f"(available: {sorted(wi)})."
                    )
                chosen = tokens
            else:
                chosen = sorted(wi, key=lambda s: wi[s]["atomic_number"])
            cols = []
            energies = []
            for sym in chosen:
                ds = wi[sym]["dataset"]
                flat = np.asarray(ds[()]).reshape(-1)
                if flat.size != nx * ny:
                    raise ValueError(
                        f"Window Integral map {sym!r} has {flat.size} pixels, "
                        f"expected {nx * ny}."
                    )
                img = flat.reshape(ny, nx)[y_sl, x_sl]
                cols.append(img)
                try:
                    fam = line_family_from_line(wi[sym]["line"]) or "K"
                    energies.append(element_energy(sym, fam)[0])
                except ValueError:
                    energies.append(float("nan"))
            cube = (
                np.stack(cols, axis=2).astype(np.float32)
                if cols else np.empty((y_sl.stop - y_sl.start, x_sl.stop - x_sl.start, 0), dtype=np.float32)
            )
            return EDSCube(
                data=cube, energies_kev=np.asarray(energies, dtype=float),
                window_elements=list(chosen), elements_available=elements_available,
                channel_width_kev=width_ev / 1000.0, start_kev=start_ev / 1000.0,
                source_path=str(path), slice_name=resolved_slice, metadata=meta,
            )

        # Spectrum file.
        if spec_ds.ndim != 2:
            raise ValueError(
                f"Spectrum dataset {spec_ds.name} must be (n_pixels, n_channels), "
                f"got shape {spec_ds.shape}; flatten/average extra axes first."
            )
        n_chan = int(spec_ds.shape[1])
        if elements is not None:
            global_windows = channel_windows(
                start_kev=start_ev / 1000.0, width_kev=width_ev / 1000.0,
                n_channels=n_chan, tokens=list(elements),
                half_width_kev=half_width_kev,
            )
            global_chans = sorted({c for chans in global_windows.values() for c in chans})
        elif channels is not None:
            global_chans = _normalise_channels(channels, n_chan)
        else:
            raise ValueError(
                f"{path.name} contains a full Spectrum cube "
                f"({ny}x{nx}x{n_chan}); refusing to load it wholesale. "
                "Pass elements=[...] (energy windows) or channels=[...]/slice."
            )
        meta["number_channels"] = n_chan
        meta["spectrum_dataset"] = spec_ds.name
        cols_arr = np.asarray(global_chans, dtype=int)
        out_h = y_sl.stop - y_sl.start
        out_w = x_sl.stop - x_sl.start
        cube = np.empty((out_h, out_w, len(global_chans)), dtype=np.float32)
        block_rows = 128
        for y0 in range(y_sl.start, y_sl.stop, block_rows):
            y1 = min(y0 + block_rows, y_sl.stop)
            chunk = np.asarray(spec_ds[y0 * nx : y1 * nx][:, cols_arr], dtype=np.float32)
            cube[y0 - y_sl.start : y1 - y_sl.start] = chunk.reshape(
                y1 - y0, nx, len(global_chans)
            )[:, x_sl, :]
    energies = (start_ev + np.asarray(global_chans, dtype=float) * width_ev) / 1000.0
    return EDSCube(
        data=cube, energies_kev=energies,
        channel_indices=np.asarray(global_chans, dtype=int),
        elements_available=elements_available,
        channel_width_kev=width_ev / 1000.0, start_kev=start_ev / 1000.0,
        source_path=str(path), slice_name=resolved_slice, metadata=meta,
    )


def load_h5oina_electron_image(path, *, slice_name: str = "1") -> np.ndarray | None:
    """Full-resolution electron (SE/BSE) image from a ``.h5oina`` file, or None."""
    path = Path(path)
    h5py = _require_h5py()
    with h5py.File(path, "r") as f:
        resolved, _eds = _find_eds_group(f, h5py, slice_name=slice_name)
        slice_grp = f[resolved]
        electron_grp = None
        for key, obj in slice_grp.items():
            if isinstance(obj, h5py.Group) and key.lower().startswith("electron image"):
                electron_grp = obj
                break
        if electron_grp is None:
            return None
        data_grp = electron_grp.get("Data")
        if not isinstance(data_grp, h5py.Group):
            return None
        candidates = []

        def collect(group):
            for obj in group.values():
                if isinstance(obj, h5py.Group):
                    collect(obj)
                elif isinstance(obj, h5py.Dataset) and obj.ndim >= 1:
                    candidates.append(obj)

        collect(data_grp)
        if not candidates:
            return None
        ds = max(candidates, key=lambda d: int(d.size))
        hdr = electron_grp.get("Header")
        xc = int(_scalar(hdr.get("X Cells"), 0)) if isinstance(hdr, h5py.Group) else 0
        yc = int(_scalar(hdr.get("Y Cells"), 0)) if isinstance(hdr, h5py.Group) else 0
        flat = np.asarray(ds[()]).reshape(-1)
        if xc > 0 and yc > 0 and flat.size == xc * yc:
            return flat.reshape(yc, xc)
        if ds.ndim == 2:
            return np.asarray(ds[()])
        raise ValueError(
            f"electron image {ds.name} has {flat.size} pixels but header "
            f"reports {xc} x {yc}."
        )


def h5oina_info(path, *, slice_name: str = "1") -> dict:
    """Summarise a ``.h5oina`` file without loading the cube."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f".h5oina file not found: {path}")
    h5py = _require_h5py()
    with h5py.File(path, "r") as f:
        resolved, eds_grp = _find_eds_group(f, h5py, slice_name)
        hdr = eds_grp["Header"]
        data_grp = eds_grp["Data"]
        nx = int(_scalar(hdr.get("X Cells"), 1))
        ny = int(_scalar(hdr.get("Y Cells"), 1))
        spec = _find_spectral_dataset(data_grp, h5py, nx * ny)
        wi = _window_integral_info(data_grp, h5py)
        electron = None
        try:
            # Cheap shape probe: reuse the public loader on the open file
            # would reopen it; instead just note presence here.
            slice_grp = f[resolved]
            for key, obj in slice_grp.items():
                if isinstance(obj, h5py.Group) and key.lower().startswith("electron image"):
                    electron = key
                    break
        except Exception:
            electron = None
        return {
            "file": str(path),
            "slice": resolved,
            "eds_group": eds_grp.name,
            "navigation_shape": (ny, nx),
            "n_pixels": nx * ny,
            "start_channel_eV": float(_scalar(hdr.get("Start Channel"), 0.0)),
            "channel_width_eV": float(_scalar(hdr.get("Channel Width"), 10.0)),
            "number_channels": int(_scalar(hdr.get("Number Channels"), 0)) or (int(spec.shape[1]) if spec is not None else None),
            "spectrum_dataset": spec.name if spec is not None else None,
            "spectrum_shape": tuple(spec.shape) if spec is not None else None,
            "spectrum_dtype": str(spec.dtype) if spec is not None else None,
            "window_integral_elements": {s: i["line"] for s, i in sorted(wi.items())},
            "has_electron_image": electron is not None,
            "electron_group": electron,
        }


# ---------------------------------------------------------------------------
# 2-D images
# ---------------------------------------------------------------------------

def _as_image_array(arr: np.ndarray, page: int) -> np.ndarray:
    arr = np.asarray(arr)
    while arr.ndim > 3:
        squeezed = np.squeeze(arr)
        if squeezed.ndim == arr.ndim:
            break
        arr = squeezed
    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            return arr[:, :, 0].astype(np.float32)
        if arr.shape[-1] in (3, 4):
            return arr[:, :, :3].astype(np.float32)  # drop alpha if present
        if 0 <= page < arr.shape[0]:
            return arr[page].astype(np.float32)
        raise ValueError(
            f"page {page} out of range for stack with {arr.shape[0]} pages."
        )
    raise ValueError(f"expected a 2-D or colour image, got shape {arr.shape}.")


def load_image(path, *, page: int = 0) -> np.ndarray:
    """Load a 2-D grayscale or colour image as ``(H, W)``/``(H, W, C)`` float32.

    Supports Pillow formats (TIFF/PNG/JPEG/BMP/GIF/WebP/PGM/PPM),
    tifffile (16-bit and multi-page TIFF), ``.npy`` and ``.npz``
    (key ``data``/``arr``/``image`` if present, else the first array).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return _as_image_array(np.load(path, allow_pickle=False), page)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.keys())
            key = next((k for k in ("data", "arr", "image", "array") if k in z), keys[0] if keys else None)
            if key is None:
                raise ValueError(f"{path} contains no arrays.")
            return _as_image_array(np.asarray(z[key]), page)
    pil_exc = None
    try:
        from PIL import Image
    except ImportError as exc:
        pil_exc = exc
        Image = None  # type: ignore
    if Image is not None:
        try:
            with Image.open(path) as img:
                n_frames = getattr(img, "n_frames", 1)
                if page >= n_frames:
                    raise ValueError(f"page {page} out of range for {n_frames}-frame image.")
                if page:
                    img.seek(page)
                mode = img.mode
                if mode in ("RGB", "L", "I", "I;16"):
                    arr = np.asarray(img)
                elif mode in ("RGBA", "RGBX", "CMYK", "P"):
                    arr = np.asarray(img.convert("RGB"))
                elif mode in ("LA", "La"):
                    arr = np.asarray(img.convert("L"))
                elif mode == "PA":
                    arr = np.asarray(img.convert("RGBA"))[:, :, :3]
                else:
                    arr = np.asarray(img)
            return _as_image_array(arr, page)
        except Exception as exc:  # noqa: BLE001 - fall back to tifffile
            pil_exc = exc
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError(
            f"could not load {path}: Pillow unavailable/failed ({pil_exc}) "
            "and tifffile is not installed. Install the images extra: "
            "`pip install 'bpfa-em[images]'`."
        ) from exc
    try:
        arr = tifffile.imread(path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"could not load image {path} with Pillow ({pil_exc}) or tifffile ({exc})."
        ) from exc
    return _as_image_array(arr, page)


def load_data(path, **kwargs):
    """Load any supported input; returns ``(array, info)``.

    Dispatches on suffix: ``.h5oina`` -> :func:`load_h5oina` (kwargs
    forwarded; ``info`` carries the :class:`EDSCube` under ``"cube"``
    and its energies); image/``.npy``/``.npz`` -> :func:`load_image`
    (``page=`` kwarg).  The returned array is ``(H, W)`` or
    ``(H, W, C)`` float32.
    """
    path = Path(path)
    if path.suffix.lower() == ".h5oina":
        cube = load_h5oina(path, **kwargs)
        info = {
            "source": str(path), "format": "h5oina", "cube": cube,
            "energies_kev": cube.energies_kev,
            "channel_indices": cube.channel_indices,
            "window_elements": cube.window_elements,
        }
        return cube.data, info
    page = int(kwargs.pop("page", 0))
    if kwargs:
        raise TypeError(f"load_image got unexpected keyword(s): {sorted(kwargs)}")
    arr = load_image(path, page=page)
    return arr, {"source": str(path), "format": path.suffix.lower().lstrip("."), "shape": tuple(arr.shape)}


__all__ = [
    "EDSCube",
    "h5oina_info",
    "load_data",
    "load_h5oina",
    "load_h5oina_electron_image",
    "load_image",
]
