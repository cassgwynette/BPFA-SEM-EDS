#!/usr/bin/env python
"""Compare SEM-EDS element maps before and after BPFA reconstruction.

The maps are computed by integrating each spectrum over a narrow window around
the principal Kalpha line of carbon, oxygen, aluminium and silicon.  The same
energy windows are used for the original and reconstructed datacubes, and each
column shares a colour scale so the two rows can be compared directly.

Usage
-----
    python element_map_comparison.py ORIGINAL.hspy RECONSTRUCTION.hspy \
        --output figures/element_maps_original_vs_reconstruction.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

import hyperspy.api as hs


# Principal Kalpha line energies (keV).
ELEMENTS = {
    "C": 0.277,
    "O": 0.525,
    "Si": 1.740,
    "Al": 1.487,
}

# Half-width of the integration window around each line (keV).
HALF_WIDTH_KEV = 0.05


def _energy_axis(signal: hs.signals.BaseSignal):
    """Return (offset, scale, units) of the signal (energy) axis."""
    ax = signal.axes_manager.signal_axes[0]
    return float(ax.offset), float(ax.scale), ax.units


def _line_window(energy: float, offset: float, scale: float, half_width: float):
    """Channel slice covering ``energy +/- half_width``."""
    lo = int(np.floor((energy - half_width - offset) / scale))
    hi = int(np.ceil((energy + half_width - offset) / scale)) + 1
    return max(lo, 0), hi


def element_maps(cube: np.ndarray, offset: float, scale: float,
                 half_width: float = HALF_WIDTH_KEV):
    """Integrate the cube over the C/O/Al/Si Kalpha windows.

    Parameters
    ----------
    cube:
        Datacube with shape ``(y, x, energy)``.
    offset, scale:
        Energy-axis calibration in keV (``E = offset + index * scale``).
    half_width:
        Half-width of each integration window in keV.

    Returns
    -------
    dict[str, np.ndarray]
        One 2-D map per element.
    """
    maps = {}
    for name, energy in ELEMENTS.items():
        lo, hi = _line_window(energy, offset, scale, half_width)
        # Sum in float64, but only over the narrow energy window so the
        # temporary is a small (y, x, n_channels) block, not a cube copy.
        maps[name] = cube[:, :, lo:hi].astype(np.float64, copy=False).sum(axis=2)
    return maps


def maps_from_file(path: str | Path, half_width: float = HALF_WIDTH_KEV):
    """Load a .hspy file with HyperSpy and compute the element maps."""
    signal = hs.load(str(path))
    offset, scale, units = _energy_axis(signal)
    if units not in ("keV", "kV"):
        raise ValueError(f"Expected an energy axis in keV, got units={units!r}.")
    if units == "kV":
        # HyperSpy already reports the axis in keV for this file, but keep the
        # conversion explicit in case a file stores it differently.
        offset *= 1000.0
        scale *= 1000.0
    maps = element_maps(np.asarray(signal.data), offset, scale, half_width)
    # Free the (possibly multi-GB) datacube before loading the next file.
    del signal
    return maps, (offset, scale)


def _robust_vmax(data: np.ndarray, q: float = 99.5) -> float:
    """Robust upper colour limit from positive/finite values."""
    vals = data[np.isfinite(data)]
    vals = vals[vals > 0]
    if vals.size:
        return float(np.percentile(vals, q))
    hi = float(np.nanmax(data)) if np.isfinite(data).any() else 0.0
    return hi if hi > 0 else 1.0


def make_figure(
    original_maps: dict[str, np.ndarray],
    reconstructed_maps: dict[str, np.ndarray],
    output_path: str | Path,
    *,
    title: str | None = None,
    gamma_original: float = 0.4,
    gamma_reconstruction: float = 0.9,
    dpi: int = 200,
    electron_image: np.ndarray | None = None,
    gamma_electron: float = 0.6,
):
    """Plot the four element maps for both cubes and save the figure.

    The original and reconstructed maps use independent display normalisation.
    The original EDS maps are extremely sparse (mostly 0/1 counts), so they need
    a bright gamma to make isolated counts visible. The BPFA reconstruction is a
    low-amplitude continuous field, so it uses a near-linear gamma and its own
    robust vmax; otherwise it is washed out by the original's integer scale.
    """
    elements = list(ELEMENTS)
    n = len(elements)
    if electron_image is not None:
        fig = plt.figure(figsize=(4.2 * n + 3.6, 8.2))
        gs = fig.add_gridspec(
            2, n + 1, width_ratios=[1.3] + [1.0] * n, hspace=0.5, wspace=0.22
        )
        # Tight inset axes with the electron image's own aspect ratio, centred
        # vertically in the first column (which spans both element rows).
        _pos = gs[:, 0].get_position(fig)
        _fig_w, _fig_h = fig.get_size_inches()
        _img_aspect = electron_image.shape[1] / max(1, electron_image.shape[0])
        _h_frac = _pos.width * (_fig_w / _fig_h) / _img_aspect
        _y0 = _pos.y0 + max(0.0, (_pos.height - _h_frac) / 2.0)
        ax_e = fig.add_axes([_pos.x0, _y0, _pos.width, _h_frac])
        e_finite = electron_image[np.isfinite(electron_image)]
        e_vmin = float(np.percentile(e_finite, 1)) if e_finite.size else 0.0
        e_vmax = float(np.percentile(e_finite, 99.5)) if e_finite.size else 1.0
        if e_vmax <= e_vmin:
            e_vmax = e_vmin + 1.0
        norm_e = PowerNorm(gamma=gamma_electron, vmin=e_vmin, vmax=e_vmax)
        im_e = ax_e.imshow(
            electron_image,
            cmap="gray",
            norm=norm_e,
            origin="upper",
            interpolation="nearest",
            aspect="equal",
        )
        ax_e.set_title("Electron image\n(dictionary training)", fontsize=11)
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        cbar_e = fig.colorbar(im_e, ax=ax_e, location="right", fraction=0.05, pad=0.02)
        cbar_e.set_label("electron counts (AU)", fontsize=8)
        cbar_e.ax.tick_params(labelsize=7)
        axes = [
            [fig.add_subplot(gs[row, col + 1]) for col in range(n)] for row in range(2)
        ]
    else:
        fig, axes_obj = plt.subplots(
            2,
            n,
            figsize=(4.2 * n, 8.0),
            constrained_layout=True,
        )
        axes = [[axes_obj[row, col] for col in range(n)] for row in range(2)]

    for col, name in enumerate(elements):
        orig = original_maps[name]
        rec = reconstructed_maps[name]

        vmax_orig = _robust_vmax(orig, q=99.9)
        vmax_rec = _robust_vmax(rec, q=99.5)
        norm_orig = PowerNorm(gamma=gamma_original, vmin=0.0, vmax=vmax_orig)
        norm_rec = PowerNorm(gamma=gamma_reconstruction, vmin=0.0, vmax=vmax_rec)

        for row, (data, label, norm) in enumerate(
            (
                (orig, "Original", norm_orig),
                (rec, "BPFA reconstruction", norm_rec),
            )
        ):
            ax = axes[row][col]
            im = ax.imshow(
                data,
                cmap="inferno",
                norm=norm,
                origin="upper",
                interpolation="nearest",
                aspect="equal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"{name} Kα ({ELEMENTS[name]:.3f} keV)\n{label}",
                fontsize=11,
            )
            cbar = fig.colorbar(
                im, ax=ax, location="bottom", fraction=0.046, pad=0.03
            )
            cbar.set_label("integrated counts (AU)", fontsize=8)
            cbar.ax.tick_params(labelsize=7)

    if title:
        fig.suptitle(title, fontsize=13)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", help="Original .hspy datacube")
    parser.add_argument("reconstruction", help="BPFA-reconstructed .hspy datacube")
    parser.add_argument(
        "--output",
        default="figures/element_maps_original_vs_reconstruction.png",
        help="Output figure path",
    )
    parser.add_argument(
        "--half-width",
        type=float,
        default=HALF_WIDTH_KEV,
        help="Half-width of each integration window in keV (default: 0.05)",
    )
    parser.add_argument(
        "--gamma-original",
        type=float,
        default=0.4,
        help="PowerNorm gamma for original sparse maps (default: 0.4)",
    )
    parser.add_argument(
        "--gamma-reconstruction",
        type=float,
        default=0.9,
        help="PowerNorm gamma for reconstructed maps (default: 0.9)",
    )
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--electron-image",
        default=None,
        help="Optional associated electron image .hspy shown as a left panel.",
    )
    parser.add_argument(
        "--gamma-electron",
        type=float,
        default=0.6,
        help="PowerNorm gamma for the electron image (default: 0.6)",
    )
    args = parser.parse_args()

    print("Computing element maps for the original cube ...")
    orig_maps, _ = maps_from_file(args.original, args.half_width)
    print("Computing element maps for the reconstruction ...")
    rec_maps, _ = maps_from_file(args.reconstruction, args.half_width)

    for name in ELEMENTS:
        o, r = orig_maps[name], rec_maps[name]
        print(
            f"{name:2s}: original sum={o.sum():10.1f} max={o.max():6.3g} | "
            f"reconstruction sum={r.sum():10.1f} max={r.max():6.3g}"
        )

    electron_image = None
    if args.electron_image:
        print(f"Loading electron image {args.electron_image} ...")
        e_signal = hs.load(str(args.electron_image))
        electron_image = np.asarray(e_signal.data, dtype=np.float64)
        del e_signal
        if electron_image.ndim == 3 and electron_image.shape[-1] == 1:
            electron_image = electron_image[:, :, 0]
        if electron_image.ndim != 2:
            raise ValueError(
                f"Expected a 2D electron image, got shape {electron_image.shape}."
            )
        print(
            f"Electron image shape={electron_image.shape} "
            f"min={electron_image.min():.6g} max={electron_image.max():.6g}"
        )

    title = (
        "SEM-EDS element maps: original vs BPFA reconstruction\n"
        f"{Path(args.original).stem}"
    )
    if electron_image is not None:
        title += "\n(dictionary learned from electron image, BPFA-improve)"
    make_figure(
        orig_maps,
        rec_maps,
        args.output,
        title=title,
        gamma_original=args.gamma_original,
        gamma_reconstruction=args.gamma_reconstruction,
        dpi=args.dpi,
        electron_image=electron_image,
        gamma_electron=args.gamma_electron,
    )


if __name__ == "__main__":
    main()
