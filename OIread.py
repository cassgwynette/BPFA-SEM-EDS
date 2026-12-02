# -*- coding: utf-8 -*-
"""
Read raw EDS spectra from Oxford Instruments .h5oina files and export them as
HyperSpy-compatible HDF5 (.hspy) files.

Usage:
    python OIread.py /path/to/folder [--output-dir /path/to/out] [--slice 1]
                      [--overwrite] [--no-electron]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import h5py
import hyperspy.api as hs
import numpy as np


def _scalar(dataset_or_val, default=None):
    """Extract a Python scalar from an h5py Dataset, attribute, or value."""
    if dataset_or_val is None:
        return default
    if isinstance(dataset_or_val, h5py.Dataset):
        arr = np.asarray(dataset_or_val[()])
    else:
        arr = np.asarray(dataset_or_val)
    if arr.size == 0:
        return default
    val = arr.reshape(-1)[0]
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def _dataset_to_python(dataset: h5py.Dataset):
    """Convert an HDF5 dataset to plain Python values (no NumPy scalars)."""
    arr = np.asarray(dataset[()])

    def convert(value):
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, np.generic):
            return value.item()
        return value

    if arr.ndim == 0 or arr.size == 1:
        return convert(arr.reshape(-1)[0])
    if arr.ndim == 1:
        return [convert(value) for value in arr]
    return [[convert(value) for value in row] for row in arr]


def _read_tree(group: h5py.Group) -> dict:
    """Recursively read an HDF5 group into a plain Python dictionary."""
    out = {}
    for key, obj in group.items():
        if isinstance(obj, h5py.Group):
            out[key] = _read_tree(obj)
        elif isinstance(obj, h5py.Dataset):
            out[key] = _dataset_to_python(obj)
    return out


def _prune_none(value):
    """Remove None/empty values so the metadata tree stays clean."""
    if isinstance(value, dict):
        cleaned = {key: _prune_none(item) for key, item in value.items()}
        return {key: item for key, item in cleaned.items() if item not in (None, "", [], {})}
    if isinstance(value, list):
        cleaned = [_prune_none(item) for item in value]
        return [item for item in cleaned if item not in (None, "", [], {})]
    return value


def _mean_dataset(data_grp: h5py.Group, name: str):
    """Return the mean of a per-pixel dataset (e.g. Live Time), or None."""
    if name not in data_grp:
        return None
    obj = data_grp[name]
    if not isinstance(obj, h5py.Dataset) or obj.size == 0:
        return None
    return float(np.nanmean(obj[()]))


def _detector_name(hdr_grp: h5py.Group):
    """Return the friendly detector name stored in Detector Type Id@Name."""
    if "Detector Type Id" not in hdr_grp:
        return None
    name = hdr_grp["Detector Type Id"].attrs.get("Name")
    return _scalar(name) if name is not None else None


def _elements_from_window_integral(data_grp: h5py.Group):
    """Return element symbols from the EDS Window Integral group, sorted by Z."""
    if "Window Integral" not in data_grp:
        return None
    window_grp = data_grp["Window Integral"]
    if not isinstance(window_grp, h5py.Group):
        return None

    elements = {}
    for name, dataset in window_grp.items():
        if not isinstance(dataset, h5py.Dataset):
            continue
        match = re.match(r"([A-Z][a-z]?)", name)
        if not match:
            continue
        symbol = match.group(1)
        atomic_number = _scalar(dataset.attrs.get("Atomic Number"), 999)
        elements[symbol] = int(atomic_number)

    if not elements:
        return None
    return [symbol for symbol, _ in sorted(elements.items(), key=lambda item: item[1])]


def _split_iso_datetime(value):
    """Split an ISO8601 acquisition date into HyperSpy General.date/time."""
    if not value:
        return None, None
    text = str(value)
    if "T" in text:
        date_part, time_part = text.split("T", 1)
        return date_part, time_part
    return text, None


def _find_eds_group(h5file: h5py.File, slice_name: str = "1") -> tuple[str, h5py.Group]:
    """Locate the EDS group inside a slice (handles 'EDS', 'EDS1', etc.)."""
    if slice_name not in h5file:
        if "Index" in h5file:
            idx_vals = np.asarray(h5file["Index"][()]).reshape(-1)
            first = idx_vals[0]
            slice_name = first.decode("utf-8") if isinstance(first, bytes) else str(first)
        else:
            slice_name = next(k for k, v in h5file.items() if isinstance(v, h5py.Group))

    slice_grp = h5file[slice_name]
    for key, obj in slice_grp.items():
        if isinstance(obj, h5py.Group) and (key == "EDS" or key.startswith("EDS")):
            return slice_name, obj

    raise KeyError(f"No EDS group found under slice '{slice_name}'.")


def _find_spectral_dataset(data_grp: h5py.Group, n_pixels: int) -> h5py.Dataset:
    """Find the spectral dataset in EDS/Data whose leading dimension matches n_pixels."""
    preferred_names = ("Spectrum", "Spectra", "Counts", "EDS Data", "Data", "Raw Data")
    candidates = []

    for name, obj in data_grp.items():
        if not isinstance(obj, h5py.Dataset):
            continue
        if obj.ndim >= 2 and obj.shape[0] == n_pixels:
            candidates.append((name, obj))

    if not candidates:
        available = {k: v.shape for k, v in data_grp.items() if isinstance(v, h5py.Dataset)}
        raise ValueError(
            f"No spectral dataset with {n_pixels} rows found in {data_grp.name}. "
            f"Available datasets: {available}"
        )

    for pref in preferred_names:
        for name, ds in candidates:
            if pref.lower() in name.lower():
                return ds

    # Otherwise pick the candidate with the largest channel/column count.
    return max(candidates, key=lambda item: int(np.prod(item[1].shape[1:])))[1]


def _find_electron_image_group(
    h5file: h5py.File, slice_name: str
) -> h5py.Group | None:
    """Locate the Electron Image group inside a slice, if present."""
    if slice_name not in h5file:
        return None
    slice_grp = h5file[slice_name]
    for key, obj in slice_grp.items():
        if isinstance(obj, h5py.Group) and key.lower().startswith("electron image"):
            return obj
    return None


def _find_electron_dataset(electron_grp: h5py.Group) -> h5py.Dataset | None:
    """Return the largest image dataset under Electron Image/Data."""
    data_grp = electron_grp.get("Data")
    if not isinstance(data_grp, h5py.Group):
        return None

    candidates = []

    def collect(group: h5py.Group) -> None:
        for obj in group.values():
            if isinstance(obj, h5py.Group):
                collect(obj)
            elif isinstance(obj, h5py.Dataset) and obj.ndim >= 1:
                candidates.append(obj)

    collect(data_grp)
    if not candidates:
        return None
    return max(candidates, key=lambda ds: int(ds.size))


def _read_electron_image(
    h5file: h5py.File, slice_name: str
) -> tuple[np.ndarray | None, dict | None, dict | None]:
    """Read the electron (SE) image as a calibrated 2D array.

    Returns ``(data, header_metadata, source_info)`` or ``(None, None, None)``
    when the file has no electron image.
    """
    electron_grp = _find_electron_image_group(h5file, slice_name)
    if electron_grp is None:
        return None, None, None

    image_ds = _find_electron_dataset(electron_grp)
    if image_ds is None:
        return None, None, None

    hdr_grp = electron_grp.get("Header")
    hdr_meta = _header_metadata(hdr_grp) if isinstance(hdr_grp, h5py.Group) else {}

    x_cells = int(_scalar(hdr_grp.get("X Cells"), 0)) if hdr_grp is not None else 0
    y_cells = int(_scalar(hdr_grp.get("Y Cells"), 0)) if hdr_grp is not None else 0
    flat = np.asarray(image_ds[()]).reshape(-1)

    if x_cells > 0 and y_cells > 0 and flat.size == x_cells * y_cells:
        data = flat.reshape((y_cells, x_cells))
    else:
        raise ValueError(
            f"Electron image {image_ds.name} has {flat.size} pixels but the header "
            f"reports {x_cells} x {y_cells} = {x_cells * y_cells}."
        )

    source_info = {
        "format": "h5oina",
        "file": str(h5file.filename),
        "slice": slice_name,
        "electron_group": electron_grp.name,
        "electron_dataset": image_ds.name,
        "electron_shape": list(data.shape),
        "electron_dtype": str(image_ds.dtype),
        "electron_compression": image_ds.compression,
    }
    return data, hdr_meta, source_info


def _resize_to(data: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a 2D image to ``shape`` (block mean, nearest-neighbour fallback)."""
    target_y, target_x = int(shape[0]), int(shape[1])
    src_y, src_x = data.shape

    if (src_y, src_x) == (target_y, target_x):
        return np.asarray(data)

    if src_y % target_y == 0 and src_x % target_x == 0:
        factor_y, factor_x = src_y // target_y, src_x // target_x
        return (
            np.asarray(data, dtype=np.float32)
            .reshape(target_y, factor_y, target_x, factor_x)
            .mean(axis=(1, 3))
        )

    y_idx = np.linspace(0, src_y - 1, target_y).round().astype(int)
    x_idx = np.linspace(0, src_x - 1, target_x).round().astype(int)
    return np.asarray(data)[np.ix_(y_idx, x_idx)]


def _header_metadata(hdr_grp: h5py.Group) -> dict:
    """Collect common EDS/header metadata from H5OINA datasets."""
    wanted = {
        "Acquisition Date": "acquisition_date",
        "Project Label": "project_label",
        "Project Notes": "project_notes",
        "Project File": "project_file",
        "Specimen Label": "specimen_label",
        "Specimen Notes": "specimen_notes",
        "Site Label": "site_label",
        "Site Notes": "site_notes",
        "Analysis Label": "analysis_label",
        "Analysis Unique Identifier": "analysis_unique_identifier",
        "Magnification": "magnification",
        "Beam Voltage": "beam_energy_kV",
        "Working Distance": "working_distance_mm",
        "Scan Rotation": "scan_rotation_rad",
        "Tilt Angle": "tilt_angle_rad",
        "Tilt Axis": "tilt_axis_rad",
        "X Cells": "x_cells",
        "Y Cells": "y_cells",
        "X Step": "x_step_um",
        "Y Step": "y_step_um",
        "Channel Width": "channel_width_eV",
        "Start Channel": "start_channel_eV",
        "Number Channels": "number_channels",
        "Energy Range": "energy_range_keV",
        "Process Time": "process_time",
        "Number Frames": "number_frames",
        "Detector Type Id": "detector_type_id",
        "Detector Elevation": "detector_elevation_rad",
        "Detector Azimuth": "detector_azimuth_rad",
        "Detector Serial Number": "detector_serial_number",
        "Processor Type": "processor_type",
        "Window Type": "window_type",
        "Binning": "binning",
        "Strobe FWHM": "strobe_fwhm_eV",
        "Strobe Area": "strobe_area_counts",
        "Bounding Box Size": "bounding_box_size_um",
        "Relative Offset": "relative_offset",
        "Relative Size": "relative_size",
        "Drift Correction": "drift_correction",
    }

    out = {}
    for h5_name, meta_name in wanted.items():
        if h5_name not in hdr_grp:
            continue
        obj = hdr_grp[h5_name]
        if isinstance(obj, h5py.Dataset) and (obj.ndim == 0 or obj.size == 1):
            out[meta_name] = _scalar(obj)
        else:
            out[meta_name] = _dataset_to_python(obj)

    detector_name = _detector_name(hdr_grp)
    if detector_name:
        out["detector_name"] = detector_name

    if "Stage Position" in hdr_grp and isinstance(hdr_grp["Stage Position"], h5py.Group):
        out["stage_position"] = _read_tree(hdr_grp["Stage Position"])

    return out


def load_h5oina_eds_to_hyperspy(
    h5oina_path: str | Path,
    slice_name: str = "1",
    attach_electron_navigator: bool = True,
) -> hs.signals.BaseSignal:
    """Open an .h5oina file and build a calibrated HyperSpy EDS spectrum image.

    When ``attach_electron_navigator`` is True and the file contains an electron
    image, a binned copy is attached as the signal's navigator. The binned copy
    is resized to the EDS navigation shape so HyperSpy can use it as the
    clickable map; the full-resolution image is exported separately.
    """
    h5oina_path = Path(h5oina_path)

    with h5py.File(h5oina_path, "r") as f:
        resolved_slice, eds_grp = _find_eds_group(f, slice_name=slice_name)
        hdr_grp = eds_grp["Header"]
        data_grp = eds_grp["Data"]

        x_cells = int(_scalar(hdr_grp.get("X Cells"), 1))
        y_cells = int(_scalar(hdr_grp.get("Y Cells"), 1))
        x_step = float(_scalar(hdr_grp.get("X Step"), 1.0))
        y_step = float(_scalar(hdr_grp.get("Y Step"), 1.0))

        # H5OINA spec: Start Channel and Channel Width in eV.
        start_ev = float(_scalar(hdr_grp.get("Start Channel"), 0.0))
        width_ev = float(_scalar(hdr_grp.get("Channel Width"), 10.0))

        n_pixels = x_cells * y_cells
        spec_ds = _find_spectral_dataset(data_grp, n_pixels=n_pixels)
        raw_spec = spec_ds[()]
        spectrum_name = spec_ds.name

        # Reshape row-major (y * x_cells + x, ...) -> (y_cells, x_cells, ...)
        channel_shape = raw_spec.shape[1:]
        hypercube = raw_spec.reshape((y_cells, x_cells, *channel_shape))

        hdr_meta = _header_metadata(hdr_grp)

        electron_data = None
        if attach_electron_navigator:
            try:
                electron_data, _, _ = _read_electron_image(f, resolved_slice)
            except Exception as exc:  # noqa: BLE001 - navigator is optional
                print(f"  WARNING: could not read electron image: {exc}")

        elements = _elements_from_window_integral(data_grp)
        live_time = _mean_dataset(data_grp, "Live Time")
        real_time = _mean_dataset(data_grp, "Real Time")

        azimuth_rad = hdr_meta.get("detector_azimuth_rad")
        elevation_rad = hdr_meta.get("detector_elevation_rad")
        tilt_rad = hdr_meta.get("tilt_angle_rad")
        azimuth_deg = float(np.rad2deg(azimuth_rad)) if azimuth_rad is not None else None
        elevation_deg = (
            float(np.rad2deg(elevation_rad)) if elevation_rad is not None else None
        )
        tilt_deg = float(np.rad2deg(tilt_rad)) if tilt_rad is not None else None

        date_str, time_str = _split_iso_datetime(hdr_meta.get("acquisition_date"))
        notes = " | ".join(
            value
            for value in (
                hdr_meta.get("project_notes"),
                hdr_meta.get("specimen_notes"),
                hdr_meta.get("site_notes"),
            )
            if value
        ) or None
        description = " / ".join(
            value
            for value in (
                hdr_meta.get("specimen_label"),
                hdr_meta.get("site_label"),
                hdr_meta.get("analysis_label"),
            )
            if value
        ) or None

        nonzero = int(np.count_nonzero(raw_spec))
        data_summary = {
            "total_counts": int(raw_spec.sum()),
            "max_counts": int(raw_spec.max()) if raw_spec.size else 0,
            "nonzero_values": nonzero,
            "nonzero_fraction": (
                float(nonzero) / float(raw_spec.size) if raw_spec.size else 0.0
            ),
        }

        metadata = {
            "General": {
                "title": hdr_meta.get("analysis_label") or h5oina_path.stem,
                "original_filename": h5oina_path.name,
                "date": date_str,
                "time": time_str,
                "notes": notes,
            },
            "Sample": {
                "description": description,
                "elements": elements,
            },
            "Acquisition_instrument": {
                "SEM": {
                    "beam_energy": hdr_meta.get("beam_energy_kV"),
                    "working_distance": hdr_meta.get("working_distance_mm"),
                    "magnification": hdr_meta.get("magnification"),
                    "Detector": {
                        "EDS": {
                            "detector": hdr_meta.get("detector_name"),
                            "detector_serial_number": hdr_meta.get(
                                "detector_serial_number"
                            ),
                            "azimuth_angle": azimuth_deg,
                            "elevation_angle": elevation_deg,
                            "live_time": live_time,
                            "real_time": real_time,
                        }
                    },
                    "Stage": {"tilt_alpha": tilt_deg},
                }
            },
            "Signal": {
                "signal_type": "EDS_SEM",
                "signal_origin": "experiment",
                "quantity": "X-rays (counts)",
            },
            "H5OINA": {
                "source": {
                    "format": "h5oina",
                    "file": str(h5oina_path),
                    "filename": h5oina_path.name,
                    "slice": resolved_slice,
                    "eds_group": eds_grp.name,
                    "spectrum_dataset": spectrum_name,
                    "spectrum_shape": list(raw_spec.shape),
                    "spectrum_dtype": str(raw_spec.dtype),
                    "spectrum_compression": spec_ds.compression,
                },
                "data_summary": data_summary,
                "header": _read_tree(hdr_grp),
            },
        }
        metadata = _prune_none(metadata)

    # HyperSpy signal with two navigation axes (y, x) and energy as signal axis.
    sig = hs.signals.Signal1D(hypercube)
    if sig.axes_manager.signal_dimension == 0:
        raise ValueError(f"Expected a spectral signal axis for {h5oina_path}")

    # axes_manager[i] follows display order; _axes preserves data-axis order.
    axes = sig.axes_manager._axes
    axes[0].name = "y"
    axes[0].units = "um"
    axes[0].scale = y_step
    axes[0].offset = 0.0

    axes[1].name = "x"
    axes[1].units = "um"
    axes[1].scale = x_step
    axes[1].offset = 0.0

    # Signal axis: energy in keV (HyperSpy EDS convention).
    energy_axis = axes[-1]
    energy_axis.name = "Energy"
    energy_axis.units = "keV"
    energy_axis.scale = width_ev / 1000.0
    energy_axis.offset = start_ev / 1000.0

    # Convert to the exspy EDSSEMSpectrum class, then merge the H5OINA metadata.
    sig.set_signal_type("EDS_SEM")
    sig.metadata.add_dictionary(metadata)

    if electron_data is not None:
        # HyperSpy requires the navigator's shape to match the navigation
        # shape, so the full-resolution electron image is binned down to the
        # EDS pixel grid here. The full-resolution image is saved separately.
        nav_data = _resize_to(electron_data, (y_cells, x_cells))
        navigator = hs.signals.Signal2D(nav_data)
        nav_axes = navigator.axes_manager._axes
        nav_axes[0].name = "y"
        nav_axes[0].units = "um"
        nav_axes[0].scale = y_step
        nav_axes[0].offset = 0.0
        nav_axes[1].name = "x"
        nav_axes[1].units = "um"
        nav_axes[1].scale = x_step
        nav_axes[1].offset = 0.0
        navigator.metadata.General.title = "Electron image (navigator)"
        sig.navigator = navigator

    return sig


def load_h5oina_electron_image(
    h5oina_path: str | Path, slice_name: str = "1"
) -> hs.signals.Signal2D | None:
    """Load the full-resolution electron (SE) image from an .h5oina file.

    Returns ``None`` when the file does not contain an electron image.
    """
    h5oina_path = Path(h5oina_path)

    with h5py.File(h5oina_path, "r") as f:
        resolved_slice, _ = _find_eds_group(f, slice_name=slice_name)
        data, hdr_meta, source_info = _read_electron_image(f, resolved_slice)

    if data is None or hdr_meta is None or source_info is None:
        return None

    x_step = float(_scalar(hdr_meta.get("x_step_um"), 1.0))
    y_step = float(_scalar(hdr_meta.get("y_step_um"), 1.0))
    tilt_rad = hdr_meta.get("tilt_angle_rad")
    tilt_deg = float(np.rad2deg(tilt_rad)) if tilt_rad is not None else None
    date_str, time_str = _split_iso_datetime(hdr_meta.get("acquisition_date"))

    signal = hs.signals.Signal2D(data)
    axes = signal.axes_manager._axes
    axes[0].name = "y"
    axes[0].units = "um"
    axes[0].scale = y_step
    axes[0].offset = 0.0
    axes[1].name = "x"
    axes[1].units = "um"
    axes[1].scale = x_step
    axes[1].offset = 0.0

    analysis_label = hdr_meta.get("analysis_label") or h5oina_path.stem
    metadata = {
        "General": {
            "title": f"{analysis_label} (Electron Image)",
            "original_filename": h5oina_path.name,
            "date": date_str,
            "time": time_str,
        },
        "Acquisition_instrument": {
            "SEM": {
                "beam_energy": hdr_meta.get("beam_energy_kV"),
                "working_distance": hdr_meta.get("working_distance_mm"),
                "magnification": hdr_meta.get("magnification"),
                "Stage": {"tilt_alpha": tilt_deg},
            }
        },
        "Signal": {
            "signal_origin": "experiment",
            "quantity": "Electron counts (SE)",
        },
        "H5OINA": {
            "source": source_info,
            "header": hdr_meta,
        },
    }
    signal.metadata.add_dictionary(_prune_none(metadata))
    return signal


def find_h5oina_files(folder: str | Path) -> list[Path]:
    """Return all .h5oina files under folder, recursively, sorted."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    return sorted(p for p in folder.rglob("*.h5oina") if p.is_file())


def output_path_for(input_path: Path, input_root: Path, output_dir: Path) -> Path:
    """Build a mirrored .hspy output path for an input .h5oina file."""
    try:
        rel = input_path.relative_to(input_root)
    except ValueError:
        rel = Path(input_path.name)
    return (output_dir / rel).with_suffix(".hspy")


def electron_output_path(spectrum_output: Path) -> Path:
    """Return the sibling path used for the full-resolution electron image."""
    return spectrum_output.with_name(f"{spectrum_output.stem}_electron.hspy")


def process_h5oina_file(
    input_path: Path,
    input_root: Path,
    output_dir: Path,
    slice_name: str = "1",
    overwrite: bool = False,
    include_electron: bool = True,
) -> dict:
    """Convert one .h5oina file to .hspy. Returns a status dict.

    The EDS spectrum image is always written. When ``include_electron`` is True
    and the source contains an electron image, the full-resolution image is
    written to a sibling ``*_electron.hspy`` file.
    """
    out_path = output_path_for(input_path, input_root, output_dir)
    result = {
        "input": str(input_path),
        "output": str(out_path),
        "status": "ok",
        "error": None,
        "electron_output": None,
        "electron_status": None,
        "electron_error": None,
        "electron_shape": None,
    }

    if out_path.exists() and not overwrite:
        result["status"] = "skipped"
        result["error"] = "output exists (use --overwrite)"
        return result

    try:
        signal = load_h5oina_eds_to_hyperspy(
            input_path,
            slice_name=slice_name,
            attach_electron_navigator=include_electron,
        )
        summary = (
            signal.metadata.as_dictionary()
            .get("H5OINA", {})
            .get("data_summary", {})
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        signal.save(str(out_path), overwrite=overwrite)
        result["shape"] = tuple(int(x) for x in signal.data.shape)
        result["dtype"] = str(signal.data.dtype)
        result["total_counts"] = summary.get("total_counts")
        result["max_counts"] = summary.get("max_counts")
        result["nonzero_values"] = summary.get("nonzero_values")
        result["has_navigator"] = signal.navigator is not None
    except Exception as exc:  # noqa: BLE001 - report per-file failures
        result["status"] = "error"
        result["error"] = str(exc)
        return result

    if include_electron:
        electron_out = electron_output_path(out_path)
        result["electron_output"] = str(electron_out)
        if electron_out.exists() and not overwrite:
            result["electron_status"] = "skipped"
            result["electron_error"] = "output exists (use --overwrite)"
        else:
            try:
                electron = load_h5oina_electron_image(
                    input_path, slice_name=slice_name
                )
                if electron is None:
                    result["electron_status"] = "missing"
                    result["electron_output"] = None
                else:
                    electron_out.parent.mkdir(parents=True, exist_ok=True)
                    electron.save(str(electron_out), overwrite=overwrite)
                    result["electron_status"] = "ok"
                    result["electron_shape"] = tuple(
                        int(x) for x in electron.data.shape
                    )
            except Exception as exc:  # noqa: BLE001 - electron image is optional
                result["electron_status"] = "error"
                result["electron_error"] = str(exc)

    return result


def process_folder(
    folder: str | Path,
    output_dir: str | Path | None = None,
    slice_name: str = "1",
    overwrite: bool = False,
    include_electron: bool = True,
) -> list[dict]:
    """Detect and convert all .h5oina files in a folder."""
    folder = Path(folder)
    output_dir = Path(output_dir) if output_dir is not None else folder
    files = find_h5oina_files(folder)

    if not files:
        print(f"No .h5oina files found in {folder}")
        return []

    print(f"Found {len(files)} .h5oina file(s) in {folder}")
    results = []
    for path in files:
        print(f"Processing: {path}")
        res = process_h5oina_file(
            path,
            input_root=folder,
            output_dir=output_dir,
            slice_name=slice_name,
            overwrite=overwrite,
            include_electron=include_electron,
        )
        results.append(res)
        if res["status"] == "ok":
            print(
                f"  OK -> {res['output']} shape={res.get('shape')} "
                f"dtype={res.get('dtype')} total_counts={res.get('total_counts')} "
                f"max_counts={res.get('max_counts')}"
            )
            if res.get("total_counts") == 0:
                print("  WARNING: the raw Spectrum dataset contains zero counts")
            if include_electron:
                electron_status = res.get("electron_status")
                if electron_status == "ok":
                    print(
                        f"  OK electron image -> {res['electron_output']} "
                        f"shape={res.get('electron_shape')}"
                    )
                elif electron_status == "skipped":
                    print(
                        f"  SKIPPED electron image -> {res['electron_output']} "
                        f"({res['electron_error']})"
                    )
                elif electron_status == "missing":
                    print("  electron image: not present in source file")
                elif electron_status == "error":
                    print(f"  WARNING electron image -> {res['electron_error']}")
        elif res["status"] == "skipped":
            print(f"  SKIPPED -> {res['output']} ({res['error']})")
        else:
            print(f"  ERROR -> {res['error']}")

    ok = sum(1 for r in results if r["status"] == "ok")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    errors = sum(1 for r in results if r["status"] == "error")
    print(f"Done. ok={ok} skipped={skipped} errors={errors}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert raw EDS spectra from .h5oina files to HyperSpy .hspy files."
    )
    parser.add_argument("folder", help="Folder containing .h5oina files (searched recursively)")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write .hspy files. Defaults to the input folder.",
    )
    parser.add_argument(
        "--slice",
        default="1",
        help="Slice name to read from each .h5oina file (default: 1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument(
        "--no-electron",
        action="store_true",
        help=(
            "Do not export the electron image or attach it as the EDS "
            "navigator."
        ),
    )
    args = parser.parse_args()

    process_folder(
        folder=args.folder,
        output_dir=args.output_dir,
        slice_name=args.slice,
        overwrite=args.overwrite,
        include_electron=not args.no_electron,
    )


if __name__ == "__main__":
    main()
