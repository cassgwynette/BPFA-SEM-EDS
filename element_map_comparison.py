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
    "Al": 1.487,
    "Si": 1.740,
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


def _shared_vmax(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Robust shared upper colour limit for one element."""
    vals = reconstructed[np.isfinite(reconstructed)]
    vals = vals[vals > 0]
    if vals.size:
        hi = float(np.percentile(vals, 99.5))
    else:
        hi = 0.0
    orig_hi = float(np.nanmax(original)) if np.isfinite(original).any() else 0.0
    vmax = max(hi, orig_hi)
    return vmax if vmax > 0 else 1.0


def make_figure(
    original_maps: dict[str, np.ndarray],
    reconstructed_maps: dict[str, np.ndarray],
    output_path: str | Path,
    *,
    title: str | None = None,
    gamma: float = 0.5,
    dpi: int = 200,
):
    """Plot the four element maps for both cubes and save the figure."""
    elements = list(ELEMENTS)
    fig, axes = plt.subplots(
        2,
        len(elements),
        figsize=(4.0 * len(elements), 7.6),
        constrained_layout=True,
    )

    for col, name in enumerate(elements):
        orig = original_maps[name]
        rec = reconstructed_maps[name]
        vmax = _shared_vmax(orig, rec)
        norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)

        for row, (data, label) in enumerate(
            ((orig, "Original"), (rec, "BPFA reconstruction"))
        ):
            ax = axes[row, col]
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
            im, ax=axes[:, col], location="bottom", fraction=0.05, pad=0.02
        )
        cbar.set_label("integrated counts (AU)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    if title:
        fig.suptitle(title, fontsize=13)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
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
    parser.add_argument("--gamma", type=float, default=0.5,
                        help="PowerNorm gamma for display (default: 0.5)")
    parser.add_argument("--dpi", type=int, default=200)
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

    title = (
        "SEM-EDS element maps: original vs BPFA reconstruction\n"
        f"{Path(args.original).stem}"
    )
    make_figure(
        orig_maps,
        rec_maps,
        args.output,
        title=title,
        gamma=args.gamma,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
