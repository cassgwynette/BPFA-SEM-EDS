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
from .patches import _as_int, crop_box


def _require_h5py():
    try:
        import h5py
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
    """Locate ``(slice_name, EDS group)``; handles ``EDS``/``EDS1``/...

    An explicitly requested slice that does not exist is an error
    (listing the available slices) rather than silently loading a
    different slice.  The sole exception is the default ``"1"``: when
    absent and the file has exactly one slice group, that group is
    used, preserving the historical convenience for files whose only
    slice is named differently.
    """
    # HDF5 group names are strings; accept slice_name=1 for "1".
    slice_name = str(slice_name)
    if slice_name not in h5file:
        candidates: list[str] = []
        if "Index" in h5file:
            try:
                idx = np.asarray(h5file["Index"][()]).reshape(-1)
            except Exception:  # noqa: BLE001 - fall through to group scan
                idx = np.asarray([])
            for first in idx:
                name = (
                    first.decode("utf-8", errors="replace")
                    if isinstance(first, bytes)
                    else str(first)
                )
                if (
                    name in h5file
                    and isinstance(h5file[name], h5py.Group)
                    and name not in candidates
                ):
                    candidates.append(name)
        if not candidates:
            candidates = [
                k for k, v in h5file.items() if isinstance(v, h5py.Group)
            ]
        if not candidates:
            raise KeyError(
                f"No slice groups found in {h5file.filename}; "
                f"cannot locate EDS slice {slice_name!r}."
            )
        if slice_name == "1" and len(candidates) == 1:
            slice_name = candidates[0]
        else:
            raise KeyError(
                f"EDS slice {slice_name!r} not found in {h5file.filename} "
                f"(available slices: {candidates})."
            )
    slice_grp = h5file[slice_name]
    if not isinstance(slice_grp, h5py.Group):
        raise KeyError(
            f"slice {slice_name!r} in {h5file.filename} is not a group."
        )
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
    """Window Integral maps as a list of per-dataset entries.

    Each entry is ``{"symbol", "family", "line", "dataset",
    "atomic_number"}``.  A list (not a symbol-keyed dict) is returned
    so that an element with both K- and L-line maps keeps *both*
    datasets instead of the later one overwriting the earlier.
    ``family`` is ``"K"``/``"L"`` inferred from the line label, or
    ``None`` when it cannot be inferred.
    """
    out = []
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
        raw_line = ds.attrs.get("X-ray Line")
        if raw_line is None:
            line = name
        elif isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = str(raw_line)
        try:
            atomic_number = int(_scalar(
                ds.attrs.get("Atomic Number"), ATOMIC_NUMBER.get(symbol, 999)
            ))
        except (TypeError, ValueError):
            atomic_number = ATOMIC_NUMBER.get(symbol, 999)
        out.append(
            {
                "symbol": symbol,
                "family": line_family_from_line(line),
                "line": line,
                "dataset": ds,
                "atomic_number": atomic_number,
            }
        )
    return out


def _wi_lines_by_symbol(wi_entries) -> dict:
    """Collapse WI entries to ``{symbol: line}`` (lines joined with ``; ``)."""
    out: dict[str, list[str]] = {}
    for entry in wi_entries:
        out.setdefault(entry["symbol"], []).append(entry["line"])
    return {sym: "; ".join(out[sym]) for sym in sorted(out)}


@dataclass
class EDSCube:
    """An extracted EDS data cube plus its calibration.

    ``data`` is ``(Y, X, E)`` float32 counts.  For spectrum files
    ``channel_indices`` holds the global spectrum channel of each
    cube channel and ``energies_kev`` their centre energies; for
    window-integral-only files each channel is one element line's map
    (``window_elements`` lists the element symbol per channel, in
    channel order, and ``window_lines`` the corresponding line label;
    an element with both K and L maps therefore appears twice).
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
    # Appended last (after metadata) to keep positional construction
    # of existing fields stable.  Parallel to ``window_elements`` for
    # window-integral cubes; ``None`` for spectrum cubes / hand-built
    # cubes that don't record line labels.
    window_lines: list | None = None

    def __post_init__(self):
        # Fail at construction on hand-built cubes whose parallel
        # metadata cannot describe the data (instead of failing
        # obscurely later in element_windows/integrate_maps).
        data = np.asarray(self.data)
        if data.ndim != 3:
            raise ValueError(
                f"EDSCube data must be 3-D (Y, X, E), got shape {data.shape}."
            )
        self.data = data
        n_channels = data.shape[2]
        for name, values in (
            ("channel_indices", self.channel_indices),
            ("energies_kev", self.energies_kev),
            ("window_elements", self.window_elements),
            ("window_lines", self.window_lines),
        ):
            if values is not None and len(values) != n_channels:
                raise ValueError(
                    f"EDSCube {name} has length {len(values)} but data has "
                    f"{n_channels} channels."
                )

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.data.shape)  # type: ignore[return-value]

    def element_windows(self, tokens, half_width_kev: float = 0.05) -> dict[str, list[int]]:
        """Channel *positions in this cube* per element token.

        For window-integral cubes this is the position(s) of the
        element's map channel(s): all of them when no line family is
        given, or only those of the requested family (``"Fe:L"``)
        when one is — except that a map whose line family is *unknown*
        (no/incapable line label) cannot be ruled out and is included
        even for a family request (best-effort, matching
        :func:`load_h5oina` selection).  For extracted spectrum cubes
        it intersects the requested energy windows with
        ``channel_indices``.
        """
        tokens = [tokens] if isinstance(tokens, str) else list(tokens)
        if not tokens:
            raise ValueError("tokens must contain at least one element token.")
        if self.window_elements is not None:
            out: dict[str, list[int]] = {}
            lines = self.window_lines or []
            for token in tokens:
                symbol, fam = parse_element_token(token)
                if symbol not in self.window_elements:
                    raise ValueError(
                        f"element {symbol!r} not in window-integral cube "
                        f"(available: {sorted(set(self.window_elements))})."
                    )
                positions = []
                for i, el in enumerate(self.window_elements):
                    if el != symbol:
                        continue
                    if fam is not None and i < len(lines):
                        line_fam = line_family_from_line(lines[i])
                        if line_fam is not None and line_fam != fam:
                            continue
                    positions.append(i)
                if not positions:
                    raise ValueError(
                        f"element {symbol!r} line family {fam!r} not in "
                        f"window-integral cube (available lines: "
                        f"{[lines[i] for i, el in enumerate(self.window_elements) if el == symbol and i < len(lines)]})."
                    )
                # Union across tokens for the same symbol (e.g. a
                # bare "Fe" token plus "Fe:L") instead of overwriting.
                out[symbol] = sorted(set(out.get(symbol, [])) | set(positions))
            return out
        if (self.channel_indices is None or self.channel_width_kev is None
                or self.start_kev is None):
            raise ValueError("this cube has no spectrum channel mapping.")
        n_global = int(self.channel_indices.max()) + 1 if self.channel_indices.size else 0
        # n_global is a lower bound only if the last channel was kept;
        # channel_windows needs the true total.  Prefer the stored
        # total, treating a present-but-None/0 value as absent (a
        # plain .get(..., default) would crash on int(None)).
        stored_total = self.metadata.get("number_channels")
        if stored_total:
            n_global = int(stored_total)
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
        chans = [_as_int(channels, "channel")]
    else:
        chans = [_as_int(c, "channel") for c in channels]
    for c in chans:
        if not 0 <= c < n_channels:
            raise ValueError(f"channel {c} out of range [0, {n_channels}).")
    return sorted(set(chans))


def _crop_slice(crop, ny: int, nx: int) -> tuple[slice, slice]:
    # Shared validation (patches.crop_box): negative/empty crops are
    # clear ValueErrors and oversized stops clip to the image, so
    # the Spectrum and Window-Integral paths below behave identically.
    (y0, y1), (x0, x1) = crop_box(crop, ny, nx)
    return slice(y0, y1), slice(x0, x1)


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
        ``((y0, y1), (x0, x1))``; see :func:`bpfa_em.patches.crop_box`
        (negative/empty crops are errors, oversized stops clip).

    Returns an :class:`EDSCube`.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f".h5oina file not found: {path}")
    if channels is not None and elements is not None:
        raise ValueError("give either channels= or elements=, not both.")
    if isinstance(elements, str):
        elements = [elements]
    if elements is not None:
        elements = list(elements)
        if not elements:
            raise ValueError("elements must contain at least one element token.")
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
        elements_available = _wi_lines_by_symbol(wi)

        if spec_ds is None:
            # Window-integral-only file: channels are element line maps
            # (one per dataset, so K and L maps of an element are
            # separate channels).
            if channels is not None:
                raise ValueError(
                    "file has no Spectrum dataset (window-integral maps "
                    "only); use elements= to select maps."
                )
            if not wi:
                raise ValueError(
                    f"{path.name} (slice {resolved_slice!r}) has neither a "
                    "Spectrum dataset nor Window Integral maps to load; "
                    "nothing to extract (check the file/slice is an EDS acquisition)."
                )
            if elements is not None:
                chosen_entries = []
                seen_ds = set()
                for token in elements:
                    symbol, fam = parse_element_token(token)
                    matches = [
                        e for e in wi
                        if e["symbol"] == symbol
                        and (fam is None or e["family"] is None or e["family"] == fam)
                    ]
                    if not matches:
                        if any(e["symbol"] == symbol for e in wi):
                            raise ValueError(
                                f"element token {token!r}: no Window Integral "
                                f"map for {symbol} line family {fam!r} "
                                f"(available lines: "
                                f"{sorted({e['line'] for e in wi if e['symbol'] == symbol})})."
                            )
                        raise ValueError(
                            f"element {symbol!r} not in Window Integral "
                            f"(available: {sorted({e['symbol'] for e in wi})})."
                        )
                    for entry in matches:
                        if id(entry["dataset"]) not in seen_ds:
                            seen_ds.add(id(entry["dataset"]))
                            chosen_entries.append(entry)
            else:
                chosen_entries = sorted(
                    wi,
                    key=lambda e: (
                        e["atomic_number"], e["symbol"],
                        {"K": 0, "L": 1}.get(e["family"], 2), e["line"],
                    ),
                )
            cols = []
            energies = []
            for entry in chosen_entries:
                sym = entry["symbol"]
                ds = entry["dataset"]
                flat = np.asarray(ds[()]).reshape(-1)
                if flat.size != nx * ny:
                    raise ValueError(
                        f"Window Integral map {entry['line']!r} has {flat.size} pixels, "
                        f"expected {nx * ny}."
                    )
                img = flat.reshape(ny, nx)[y_sl, x_sl]
                cols.append(img)
                try:
                    fam = entry["family"] or "K"
                    energies.append(element_energy(sym, fam)[0])
                except ValueError:
                    energies.append(float("nan"))
            cube = (
                np.stack(cols, axis=2).astype(np.float32)
                if cols else np.empty((y_sl.stop - y_sl.start, x_sl.stop - x_sl.start, 0), dtype=np.float32)
            )
            return EDSCube(
                data=cube, energies_kev=np.asarray(energies, dtype=float),
                window_elements=[e["symbol"] for e in chosen_entries],
                elements_available=elements_available,
                channel_width_kev=width_ev / 1000.0, start_kev=start_ev / 1000.0,
                source_path=str(path), slice_name=resolved_slice, metadata=meta,
                window_lines=[e["line"] for e in chosen_entries],
            )

        # Spectrum file.
        if spec_ds.ndim != 2:
            raise ValueError(
                f"Spectrum dataset {spec_ds.name} must be (n_pixels, n_channels), "
                f"got shape {spec_ds.shape}; flatten/average extra axes first."
            )
        # The channels= path never calls channel_windows, so a zero/
        # negative/non-finite Channel Width (or NaN Start Channel)
        # would otherwise silently produce nonsense centre energies.
        if not (np.isfinite(start_ev) and np.isfinite(width_ev) and width_ev > 0):
            raise ValueError(
                "invalid Spectrum calibration in header: "
                f"Start Channel={start_ev!r} eV, Channel Width={width_ev!r} eV "
                "(both must be finite and width > 0)."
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
        if not global_chans:
            raise ValueError(
                "empty channel selection: pass at least one channel "
                "or element token."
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
    # Centre energy of each channel: channel c covers
    # [start + c*width, start + (c+1)*width), so its centre is at
    # start + (c + 0.5) * width (previously the low edge was returned
    # despite EDSCube documenting centre energies).
    energies = (start_ev + (np.asarray(global_chans, dtype=float) + 0.5) * width_ev) / 1000.0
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
        arr = np.asarray(ds[()])
        if arr.ndim == 2:
            # Respect the stored 2-D shape: header (Y Cells, X Cells)
            # as-is, transposed (X, Y) storage transposed back.
            # (Previously any 2-D dataset was flattened and reshaped
            # to (yc, xc), scrambling (xc, yc)-stored images.)
            if xc > 0 and yc > 0:
                if arr.shape == (yc, xc):
                    return arr
                if arr.shape == (xc, yc):
                    return arr.T
            return arr
        flat = arr.reshape(-1)
        if xc > 0 and yc > 0 and flat.size == xc * yc:
            return flat.reshape(yc, xc)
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
        # Cheap presence probe only (the public loader would reopen
        # the file); _find_eds_group already validated the slice group.
        electron = next(
            (
                key
                for key, obj in f[resolved].items()
                if isinstance(obj, h5py.Group)
                and key.lower().startswith("electron image")
            ),
            None,
        )
        return {
            "file": str(path),
            "slice": resolved,
            "eds_group": eds_grp.name,
            "navigation_shape": (ny, nx),
            "n_pixels": nx * ny,
            "start_channel_eV": float(_scalar(hdr.get("Start Channel"), 0.0)),
            "channel_width_eV": float(_scalar(hdr.get("Channel Width"), 10.0)),
            # The Spectrum dataset shape is authoritative when present
            # (the header value can disagree in corrupt/edited files).
            "number_channels": (int(spec.shape[1]) if spec is not None
                                else int(_scalar(hdr.get("Number Channels"), 0)) or None),
            "spectrum_dataset": spec.name if spec is not None else None,
            "spectrum_shape": tuple(spec.shape) if spec is not None else None,
            "spectrum_dtype": str(spec.dtype) if spec is not None else None,
            "window_integral_elements": _wi_lines_by_symbol(wi),
            "has_electron_image": electron is not None,
            "electron_group": electron,
        }


# ---------------------------------------------------------------------------
# 2-D images
# ---------------------------------------------------------------------------

def _as_image_array(arr: np.ndarray, page: int = 0, *, axis0_is_pages: bool = False) -> np.ndarray:
    """Normalise a loaded array to ``(H, W)`` or ``(H, W, C)`` float32.

    A 3-D array is interpreted as an image/cube ``(H, W, C)`` and
    returned with *all* channels kept (any ``C``, including 2 or 4+),
    except a singleton trailing channel which is dropped.  A 4-D
    array can only be a page stack ``(pages, H, W, C)``, so axis 0 is
    always treated as pages there (``page=0`` selects the first
    frame instead of erroring).  For 3-D arrays axis 0 is treated as
    pages only when ``axis0_is_pages`` is set (multi-page TIFF data
    read via tifffile, which returns the whole stack at once; the
    caller decides from the TIFF series axes, since a stack and a
    colour image are both 3-D).  Callers that have already selected
    a frame (Pillow ``seek``) must pass ``axis0_is_pages=False``.
    """
    arr = np.asarray(arr)
    if arr.dtype.kind == "c":
        raise ValueError(
            f"expected a real-valued image, got complex dtype {arr.dtype}."
        )
    # Drop redundant trailing singleton axes only, while >3-D remains
    # ((H, W, 1, 1) -> (H, W, 1), dropped below).  A generic squeeze
    # would also remove singleton *spatial* axes (e.g. (pages, 1, W, C)
    # -> (pages, W, C)), silently scrambling 1-row page stacks.
    while arr.ndim > 3 and arr.shape[-1] == 1 and arr.shape[-2] == 1:
        arr = arr[..., 0]
    selected_page = False
    if arr.ndim == 4 or (axis0_is_pages and arr.ndim == 3):
        if not 0 <= page < arr.shape[0]:
            raise ValueError(
                f"page {page} out of range for stack with {arr.shape[0]} pages."
            )
        arr = arr[page]
        selected_page = True
    if arr.ndim == 2:
        if axis0_is_pages and not selected_page and page != 0:
            raise ValueError(f"page {page} out of range for a single-page image.")
        return arr.astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            return arr[:, :, 0].astype(np.float32)
        return arr.astype(np.float32)
    raise ValueError(f"expected a 2-D or colour image, got shape {arr.shape}.")


def load_image(path, *, page: int = 0) -> np.ndarray:
    """Load a 2-D grayscale or colour image as ``(H, W)``/``(H, W, C)`` float32.

    Supports Pillow formats (TIFF/PNG/JPEG/BMP/GIF/WebP/PGM/PPM),
    tifffile (16-bit and multi-page TIFF), ``.npy`` and ``.npz``
    (key ``data``/``arr``/``image`` if present, else the first array).
    ``.npy``/``.npz`` arrays are returned as stored — ``(H, W)`` or
    ``(H, W, C)`` with any channel count ``C`` (e.g. an extracted EDS
    cube fed back in) — except that a nonzero ``page`` selects along
    axis 0 for stacked arrays, and a 4-D ``(pages, H, W, C)`` stack
    always selects ``page`` along axis 0.  For multi-page TIFFs, ``page``
    selects the frame.  A negative ``page`` is rejected up front for
    every format (previously some formats silently ignored it or
    masked it behind a fallback-loader error).
    """
    page = _as_int(page, "page")
    if page < 0:
        raise ValueError(f"page must be >= 0, got {page}.")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        # Arrays are stored data: keep (H, W, C) as-is at page=0; a
        # nonzero page explicitly requests axis-0 (stack) selection.
        return _as_image_array(
            np.load(path, allow_pickle=False), page, axis0_is_pages=(page != 0)
        )
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys = list(z.keys())
            key = next((k for k in ("data", "arr", "image", "array") if k in z), keys[0] if keys else None)
            if key is None:
                raise ValueError(f"{path} contains no arrays.")
            return _as_image_array(
                np.asarray(z[key]), page, axis0_is_pages=(page != 0)
            )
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
            # Pillow already seeked to ``page`` above: this is a single
            # frame, never a stack.
            return _as_image_array(arr, page, axis0_is_pages=False)
        except Exception as exc:  # fall back to tifffile below
            # Our own page-range validation must not be masked behind
            # the tifffile fallback (or its "not installed" error).
            if isinstance(exc, ValueError) and "out of range for" in str(exc) \
                    and str(exc).startswith(f"page {page}"):
                raise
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
        with tifffile.TiffFile(path) as tif:
            arr = tif.asarray()
            axes = str(tif.series[0].axes) if tif.series else ""
    except Exception as exc:
        raise RuntimeError(
            f"could not load image {path} with Pillow ({pil_exc}) or tifffile ({exc})."
        ) from exc
    # tifffile returns the whole stack at once, but a single-page
    # colour TIFF is also 3-D (H, W, samples): treating axis 0 as
    # pages unconditionally would return its first row.  The series
    # axes say which: a leading 'T'/'Z' axis is the page/volume axis,
    # a leading 'Y' is an ordinary image (colour stays (H, W, C)).
    axis0_is_pages = bool(axes) and axes[0] in "TZ"
    return _as_image_array(arr, page, axis0_is_pages=axis0_is_pages)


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
    # No int() coercion: load_image validates page via _as_int.
    page = kwargs.pop("page", 0)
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
