"""Sparse-sampling comparison sweep: BPFA-EM at several observed fractions.

Runs BPFA-EM reconstructions of one input at several random-mask observed
fractions (default 2%, 5%, 10%, 20%, 30% of pixels/voxels sampled) and
writes a comparison figure:

* **2-D / colour images** (TIFF, PNG, JPEG, ...): rows are the observed
  fractions, columns are ``Original | Sparse sample | Reconstruction``;
  reconstruction (and sparse-sample) panels are annotated with PSNR and
  SSIM against the original.
* **EDS cubes** (``.h5oina``): the extracted energy-window cube is
  sparsely sampled and reconstructed at each fraction, the reconstructions
  are integrated over the requested element windows, and one figure shows
  the in-file electron image (top banner, unless ``--no-electron-panel``),
  then per element: Original, and per fraction Sparse sample +
  Reconstruction, each reconstruction annotated with that element map's
  PSNR and SSIM.

Here "fraction"/"sparsity" always means the fraction *observed*,
given as a plain fraction in ``(0, 1]`` (``0.02`` = 2% of pixels
sampled, ``0.1`` = 10%): on the command line
(``--fractions``/``--sparsities`` here and in
``examples/sparse_sampling_comparison.py``), in the programmatic
:func:`run_sparse_sampling_sweep`, and in ``bpfa-em reconstruct
--mask-frac``.  A fresh BPFA-EM model is trained from each
sparse sample alone, so the comparison is fair across fractions.
PSNR/SSIM use only NumPy/SciPy (no scikit-image dependency);
matplotlib is needed only for the figure (the ``images`` extra).

Examples
--------
    # Any image
    bpfa-em sparse-compare photo.tiff --output figures/photo_sparse.png

    # EDS cube, garnet elements, quick cropped test
    bpfa-em sparse-compare "map.h5oina" --elements C O Si Al \\
        --crop 256 --output figures/map_sparse.png

    # Same via the standalone script (from the BPFA-EM folder);
    # --fractions takes fractions in (0, 1]: 0.05 0.3 = 5% and 30% observed
    python examples/sparse_sampling_comparison.py image.png --fractions 0.05 0.3
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .elements import (
    ATOMIC_NUMBER,
    element_energy,
    line_family_from_line,
    parse_element_token,
)
from .io import h5oina_info, load_h5oina, load_h5oina_electron_image, load_image
from .model import BPFAEM
from .patches import _as_float64, _as_int, apply_crop, crop_arg, crop_box

__all__ = [
    "DEFAULT_FRACTIONS",
    "FractionResult",
    "add_sparse_compare_args",
    "build_parser",
    "crop_arg",
    "integrate_maps_from_cube",
    "main",
    "make_eds_figure",
    "make_image_figure",
    "make_random_mask",
    "psnr",
    "run_sparse_sampling_sweep",
    "ssim",
]

DEFAULT_FRACTIONS = (0.02, 0.05, 0.10, 0.20, 0.30)
_DEFAULT_ELEMENTS = ["C", "O", "Si", "Al"]


def _fmt_fraction(fraction: float) -> str:
    """Observed fraction as a percent label (``0.001 -> '0.1%'``).

    ``f"{f:.0%}"`` renders tiny fractions as ``0%`` and makes close
    fractions (0.099 vs 0.1) indistinguishable in figure panels.
    """
    return f"{100.0 * float(fraction):.3g}%"


# ---------------------------------------------------------------------------
# Metrics (NumPy/SciPy only)
# ---------------------------------------------------------------------------

def psnr(reference, estimate, data_range=None) -> float:
    """Peak signal-to-noise ratio (dB) of ``estimate`` vs ``reference``.

    MSE is over all entries (all channels jointly for 3-D input).
    ``data_range`` is the peak range; ``None`` uses
    ``max(reference) - min(reference)`` (1.0 for a constant reference),
    matching the rest of this repository.  Returns ``inf`` for an exact
    match and ``nan`` for an empty input.
    """
    ref = _as_float64(reference, "reference")
    est = _as_float64(estimate, "estimate")
    if ref.shape != est.shape:
        raise ValueError(f"shape mismatch: reference {ref.shape} vs estimate {est.shape}.")
    if ref.size == 0:
        return float("nan")
    mse = float(np.mean((ref - est) ** 2))
    if mse == 0.0:
        return float("inf")
    if data_range is None:
        peak = float(np.ptp(ref)) or 1.0
    else:
        if isinstance(data_range, (bool, np.bool_)):
            raise ValueError(
                f"data_range must be positive and finite, got {data_range!r}."
            )
        peak = float(data_range)
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError(f"data_range must be positive and finite, got {data_range!r}.")
    return 20.0 * np.log10(peak) - 10.0 * np.log10(mse)


def _ssim_2d(x: np.ndarray, y: np.ndarray, data_range: float) -> float:
    """Gaussian-window SSIM (Wang et al. 2004) for one 2-D channel."""
    if data_range <= 0 or not np.isfinite(data_range):
        return 1.0 if np.array_equal(x, y) else 0.0
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    sigma, truncate = 1.5, 3.5  # ~11x11 Gaussian window, as in skimage

    def filt(a):
        return gaussian_filter(a, sigma, mode="nearest", truncate=truncate)

    mux, muy = filt(x), filt(y)
    sx = np.maximum(filt(x * x) - mux * mux, 0.0)
    sy = np.maximum(filt(y * y) - muy * muy, 0.0)
    sxy = filt(x * y) - mux * muy
    ssim_map = ((2.0 * mux * muy + c1) * (2.0 * sxy + c2)) / (
        (mux * mux + muy * muy + c1) * (sx + sy + c2)
    )
    return float(np.mean(ssim_map))


def ssim(reference, estimate, data_range=None) -> float:
    """Structural similarity (SSIM) of ``estimate`` vs ``reference``.

    Gaussian-window SSIM as in scikit-image (``K1=0.01``, ``K2=0.03``,
    sigma 1.5 px), implemented with SciPy so the package needs no
    scikit-image dependency; agrees with ``skimage.metrics`` to ~0.01.
    For 3-D input the per-channel SSIMs are averaged, each with its own
    ``data_range`` (its reference peak-to-peak range) unless a scalar
    ``data_range`` is given.  Returns 1.0 for an exact match.
    """
    ref = _as_float64(reference, "reference")
    est = _as_float64(estimate, "estimate")
    if ref.shape != est.shape:
        raise ValueError(f"shape mismatch: reference {ref.shape} vs estimate {est.shape}.")
    if ref.size == 0:
        return float("nan")
    if data_range is not None:
        # Match psnr(): an explicit non-positive/non-finite range is
        # an error, not a silent 0.0/1.0 from _ssim_2d's guard.
        if isinstance(data_range, (bool, np.bool_)):
            raise ValueError(
                f"data_range must be positive and finite, got {data_range!r}."
            )
        dr_given = float(data_range)
        if not np.isfinite(dr_given) or dr_given <= 0:
            raise ValueError(
                f"data_range must be positive and finite, got {data_range!r}."
            )
    if ref.ndim == 2:
        dr = float(data_range) if data_range is not None else float(np.ptp(ref)) or 1.0
        return _ssim_2d(ref, est, dr)
    if ref.ndim == 3:
        vals = []
        for c in range(ref.shape[2]):
            dr = float(data_range) if data_range is not None else float(np.ptp(ref[:, :, c])) or 1.0
            vals.append(_ssim_2d(ref[:, :, c], est[:, :, c], dr))
        return float(np.mean(vals))
    raise ValueError(f"ssim expects a 2-D or 3-D array, got shape {ref.shape}.")


# ---------------------------------------------------------------------------
# Masks and the sweep itself
# ---------------------------------------------------------------------------

def _exact_spatial_mask(h: int, w: int, fraction: float, rng) -> np.ndarray:
    """(H, W) mask with ``round(fraction * H * W)`` observed pixels.

    The count is at least 1 (for ``fraction > 0``): on small images a
    tiny fraction would otherwise round to an all-unobserved mask,
    which makes any downstream fit/sweep degenerate.
    """
    mask = np.zeros(h * w, dtype=bool)
    k = min(h * w, max(1, round(fraction * h * w)))
    mask[rng.permutation(h * w)[:k]] = True
    return mask.reshape(h, w)


def make_random_mask(shape, fraction: float, mode: str = "spatial", rng=None) -> np.ndarray:
    """Random observation mask at an observed ``fraction`` in ``(0, 1]``.

    ``shape`` is ``(H, W)`` or ``(H, W, C)``; the returned mask has the
    same shape.  Modes:

    * ``"spatial"`` — one 2-D pixel mask shared by all channels (exact
      count; the usual sparse-sampling/dwell setting for SEM/STEM and EDS);
    * ``"spatial-independent"`` — an independent exact-count pixel mask
      per channel;
    * ``"voxel"`` — independent Bernoulli sampling of every voxel.

    ``rng`` may be an int seed, ``SeedSequence``, or ``Generator``.
    """
    shape = tuple(_as_int(s, "shape entry") for s in shape)
    if len(shape) not in (2, 3) or any(s < 1 for s in shape):
        raise ValueError(f"shape must be (H, W) or (H, W, C), got {shape}.")
    if isinstance(fraction, (bool, np.bool_, str, bytes)):
        raise TypeError(f"fraction must be a number, got {type(fraction).__name__}.")
    fraction = float(fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}.")
    if mode not in ("spatial", "spatial-independent", "voxel"):
        raise ValueError(f"unknown mask mode {mode!r}.")
    rng = np.random.default_rng(rng)
    h, w = shape[:2]
    c = shape[2] if len(shape) == 3 else 1
    if mode == "spatial" or c == 1:
        mask2 = _exact_spatial_mask(h, w, fraction, rng)
        mask3 = np.broadcast_to(mask2[:, :, None], (h, w, c)).copy()
    elif mode == "spatial-independent":
        mask3 = np.stack(
            [_exact_spatial_mask(h, w, fraction, rng) for _ in range(c)], axis=2
        )
    else:  # voxel, one channel at a time to bound memory
        mask3 = np.empty((h, w, c), dtype=bool)
        for ch in range(c):
            mask3[:, :, ch] = rng.random((h, w)) < fraction
    return mask3[:, :, 0] if len(shape) == 2 else mask3


@dataclass
class FractionResult:
    """One fraction of the sweep: mask, sparse sample, reconstruction."""

    fraction: float  # requested observed fraction
    actual_fraction: float  # mask.mean() actually realised
    observed_count: int
    total_count: int
    mask: np.ndarray  # same shape/ndim as the sweep input, True = observed
    sparse: np.ndarray  # input where observed, else 0 (input units/shape)
    reconstruction: np.ndarray  # BPFA-EM reconstruction (input units/shape)
    elapsed_s: float
    psnr_sparse: float = float("nan")
    psnr_reconstruction: float = float("nan")
    channel_scale: list | None = None  # per-channel scale used, if any
    active_atoms: int | None = None


def _observed_channel_scale(data3: np.ndarray, mask3: np.ndarray) -> np.ndarray:
    """Per-channel RMS over *observed* entries (1.0 where undefined)."""
    scales = np.ones(data3.shape[2])
    global_vals = data3[mask3]
    global_rms = float(np.sqrt(np.mean(global_vals ** 2))) if global_vals.size else 0.0
    for c in range(data3.shape[2]):
        vals = data3[:, :, c][mask3[:, :, c]]
        rms = float(np.sqrt(np.mean(vals ** 2))) if vals.size else 0.0
        scales[c] = rms if rms > 0 else (global_rms if global_rms > 0 else 1.0)
    return scales


def run_sparse_sampling_sweep(
    data,
    fractions=DEFAULT_FRACTIONS,
    *,
    mask_mode: str = "spatial",
    seed: int = 0,
    per_channel_scale: bool = True,
    model_params: dict | None = None,
    verbose: bool = True,
) -> list[FractionResult]:
    """Reconstruct ``data`` at each observed fraction with a fresh BPFA-EM.

    ``data`` is ``(H, W)`` or ``(H, W, C)`` (an EDS energy-window cube
    included).  Each fraction gets an independent spawned mask/model seed
    derived from ``seed`` and a dictionary learned *only* from that
    fraction's sparse sample.  ``model_params`` are forwarded to
    :class:`~bpfa_em.BPFAEM` (e.g. ``K``, ``patch_size``, ``n_epochs``);
    ``seed`` there is overridden per fraction.

    With ``per_channel_scale`` (default) and ``C > 1``, each channel is
    divided by its observed-entry RMS before fitting and the
    reconstruction is rescaled afterwards — otherwise one global RMS
    makes weak (e.g. tail/background) EDS channels negligible.
    Set ``verbose=False`` to suppress the per-fraction progress line.
    """
    raw = _as_float64(data, "data")
    if raw.ndim not in (2, 3):
        raise ValueError(f"data must be 2-D or 3-D, got shape {raw.shape}.")
    was_2d = raw.ndim == 2
    data3 = raw[:, :, None] if was_2d else raw
    finite = np.isfinite(data3)
    data3 = np.where(finite, data3, 0.0)
    if isinstance(fractions, (str, bytes)):
        raise ValueError(
            "fractions must be an iterable of numbers in (0, 1], "
            f"got {fractions!r}."
        )
    try:
        fractions = sorted({float(f) for f in fractions})
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "fractions must be an iterable of numbers in (0, 1]."
        ) from exc
    if not fractions or any(not 0.0 < f <= 1.0 for f in fractions):
        raise ValueError(f"fractions must be non-empty values in (0, 1], got {fractions}.")
    params = dict(model_params or {})

    results: list[FractionResult] = []
    frac_seeds = np.random.SeedSequence(seed).spawn(len(fractions))
    for fraction, fss in zip(fractions, frac_seeds):
        mask_ss, model_ss = fss.spawn(2)
        mask3 = make_random_mask(data3.shape, fraction, mask_mode, mask_ss)
        mask3 &= finite
        if not mask3.any():
            raise ValueError(
                f"fraction {fraction} produced an empty observation mask "
                f"for data shape {data3.shape} ({mask_mode} mode); "
                "increase the fraction or image size."
            )
        scale = _observed_channel_scale(data3, mask3) \
            if per_channel_scale and data3.shape[2] > 1 else None
        fit_data = data3 / scale[None, None, :] if scale is not None else data3

        t0 = time.perf_counter()
        model = BPFAEM(seed=model_ss, **{k: v for k, v in params.items() if k != "seed"})
        rec3 = np.asarray(model.fit_reconstruct(fit_data, mask3).reconstruction, dtype=np.float64)
        elapsed = time.perf_counter() - t0
        if scale is not None:
            rec3 = rec3 * scale[None, None, :]
        sparse3 = np.where(mask3, data3, 0.0)

        def _squeeze(a):
            return a[:, :, 0] if was_2d else a

        mask_out = mask3[:, :, 0] if was_2d else mask3
        rec_out, sparse_out = _squeeze(rec3), _squeeze(sparse3)
        results.append(FractionResult(
            fraction=fraction,
            actual_fraction=float(mask3.mean()),
            observed_count=int(mask3.sum()),
            total_count=int(mask3.size),
            mask=mask_out,
            sparse=sparse_out.astype(np.float32),
            reconstruction=rec_out.astype(np.float32),
            elapsed_s=float(elapsed),
            psnr_sparse=psnr(data3, sparse3),
            psnr_reconstruction=psnr(data3, rec3),
            channel_scale=[float(v) for v in scale] if scale is not None else None,
            active_atoms=int(np.count_nonzero(model.pi_mean_ > 1e-3))
            if model.pi_mean_ is not None else None,
        ))
        if verbose:
            print(
                f"  {_fmt_fraction(fraction)} observed ({results[-1].observed_count:,}/"
                f"{results[-1].total_count:,} entries, actual "
                f"{results[-1].actual_fraction:.2%}): PSNR "
                f"sparse={results[-1].psnr_sparse:.2f} dB -> reconstruction="
                f"{results[-1].psnr_reconstruction:.2f} dB in {elapsed:.1f}s",
                flush=True,
            )
    return results


def integrate_maps_from_cube(cube, windows: dict[str, list[int]]) -> dict[str, np.ndarray]:
    """Sum a ``(H, W, C)`` cube over each element's channel positions.

    A window value may be a single channel index or a list of them.
    """
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError(f"cube must be 3-D (H, W, C), got shape {cube.shape}.")
    n_channels = cube.shape[2]
    out = {}
    for el, idx in windows.items():
        # Normalise to a validated index list: negative indices would
        # otherwise silently wrap to the last channel via NumPy.
        if isinstance(idx, (int, np.integer, np.bool_)) or np.isscalar(idx):
            indices = [_as_int(idx, f"window index for {el!r}")]
        else:
            indices = [_as_int(i, f"window index for {el!r}") for i in idx]
        if not indices:
            raise ValueError(f"window for {el!r} must contain at least one channel index.")
        for i in indices:
            if not 0 <= i < n_channels:
                raise ValueError(
                    f"window index {i} for {el!r} out of range [0, {n_channels})."
                )
        out[el] = cube[:, :, indices].sum(axis=2)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _fmt_db(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if np.isinf(value):
        return "inf dB"
    return f"{value:.2f} dB"


def _fmt_metrics(p: float, s: float) -> str:
    s_txt = "n/a" if np.isnan(s) else f"{s:.3f}"
    return f"PSNR {_fmt_db(p)} · SSIM {s_txt}"


def _robust_vmax(data, q: float = 99.9) -> float:
    """Positive-percentile vmax for count-like maps (repo convention)."""
    arr = np.asarray(data, dtype=np.float64)
    vals = arr[np.isfinite(arr)]
    vals = vals[vals > 0]
    return float(np.percentile(vals, q)) if vals.size else 1.0


def _validate_figure_params(gamma, dpi):
    """Validate shared figure parameters before importing matplotlib."""
    if isinstance(gamma, (bool, np.bool_, str, bytes)):
        raise TypeError(f"gamma must be a number, got {type(gamma).__name__}.")
    gamma = float(gamma)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be positive and finite, got {gamma!r}.")
    if isinstance(dpi, (bool, np.bool_, str, bytes)):
        raise TypeError(f"dpi must be a number, got {type(dpi).__name__}.")
    dpi = float(dpi)
    if not np.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"dpi must be positive and finite, got {dpi!r}.")
    return gamma, dpi


def _require_matplotlib():
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - exercised only without mpl
        raise RuntimeError(
            "matplotlib is required for figures; install the images extra: "
            "`pip install 'bpfa-em[images]'`."
        ) from exc
    matplotlib.use("Agg")
    return matplotlib


_ELEMENT_HUES = {  # same monochromatic ramps as BPFA-python/h5oina_reconstruct.py
    "C": (0.15, 0.35, 1.00), "O": (1.00, 0.12, 0.08), "Na": (0.62, 0.25, 1.00),
    "Mg": (0.10, 0.85, 0.30), "Al": (1.00, 0.55, 0.08), "Si": (0.05, 0.80, 0.90),
    "P": (0.55, 0.95, 0.20), "K": (1.00, 0.85, 0.10), "Ca": (1.00, 0.30, 0.70),
    "Ti": (0.40, 0.90, 0.60), "Mn": (0.85, 0.45, 0.15), "Fe": (1.00, 0.45, 0.85),
    "Zr": (0.70, 0.70, 1.00),
}
_element_cmap_cache: dict = {}


def _element_colormap(element: str):
    import colorsys

    import matplotlib as mpl

    el = str(element).split()[0].capitalize()
    if el not in _element_cmap_cache:
        if el in _ELEMENT_HUES:
            rgb = _ELEMENT_HUES[el]
        else:
            hue = (sum((i + 1) * ord(c) for i, c in enumerate(el)) % 360) / 360.0
            rgb = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        _element_cmap_cache[el] = mpl.colors.LinearSegmentedColormap.from_list(
            f"{el}_mono", [(0.0, 0.0, 0.0), rgb]
        )
    return _element_cmap_cache[el]


def _display_range(image: np.ndarray):
    """Robust per-channel (lo, hi) display ranges from the original."""
    img = np.asarray(image, dtype=np.float64)
    chans = [img] if img.ndim == 2 else [img[:, :, c] for c in range(img.shape[2])]
    los, his = [], []
    for ch in chans:
        finite = ch[np.isfinite(ch)]
        lo = float(np.percentile(finite, 1)) if finite.size else 0.0
        hi = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        los.append(lo)
        his.append(hi if hi > lo else lo + 1.0)
    return (los[0], his[0]) if img.ndim == 2 else (np.asarray(los), np.asarray(his))


def _to_rgb_display(img, lo, hi, gamma: float) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0) ** gamma


def make_image_figure(original, results, output_path, *, title: str,
                      metrics: list[dict] | None = None, dpi: int = 180,
                      gamma: float = 0.7):
    """Original | Sparse | Reconstruction rows (one per fraction).

    ``results`` are :class:`FractionResult` ``results``; ``metrics`` is an
    optional parallel list of dicts with ``psnr_sparse``/``ssim_sparse``/
    ``psnr_reconstruction``/``ssim_reconstruction`` (computed from the
    results when omitted — SSIM included).
    """
    results = list(results)
    if not results:
        raise ValueError(
            "make_image_figure requires at least one FractionResult "
            "(got empty results)."
        )
    if metrics is not None and len(metrics) != len(results):
        raise ValueError(
            f"metrics must be parallel to results ({len(results)}), "
            f"got {len(metrics)} entries."
        )
    gamma, dpi = _validate_figure_params(gamma, dpi)
    original = np.asarray(original)
    if original.ndim not in (2, 3):
        raise ValueError(
            f"make_image_figure expects a 2-D or 3-D image, got shape {original.shape}."
        )
    for i, r in enumerate(results):
        for attr in ("sparse", "reconstruction"):
            arr = np.asarray(getattr(r, attr))
            if arr.shape != original.shape:
                raise ValueError(
                    f"results[{i}].{attr} shape {arr.shape} does not match "
                    f"original shape {original.shape}."
                )
    _require_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    is_color = original.ndim == 3
    lo, hi = _display_range(original)
    if metrics is None:
        metrics = [{
            "psnr_sparse": r.psnr_sparse,
            "ssim_sparse": ssim(original, r.sparse),
            "psnr_reconstruction": r.psnr_reconstruction,
            "ssim_reconstruction": ssim(original, r.reconstruction),
        } for r in results]
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(10.8, 3.4 * n + 1.2),
                             constrained_layout=True, squeeze=False)
    last_im = None
    for row, (r, m) in enumerate(zip(results, metrics)):
        panels = [
            ("Original" if row == 0 else "", original),
            (f"{_fmt_fraction(r.fraction)} sparse sample\n{_fmt_metrics(m['psnr_sparse'], m['ssim_sparse'])}", r.sparse),
            (f"{_fmt_fraction(r.fraction)} reconstruction\n{_fmt_metrics(m['psnr_reconstruction'], m['ssim_reconstruction'])}", r.reconstruction),
        ]
        for col, (ptitle, img) in enumerate(panels):
            ax = axes[row][col]
            if is_color:
                ax.imshow(_to_rgb_display(img, lo, hi, gamma), interpolation="nearest", aspect="equal")
            else:
                last_im = ax.imshow(img, cmap="gray",
                                    norm=PowerNorm(gamma=gamma, vmin=float(lo), vmax=float(hi)),
                                    interpolation="nearest", aspect="equal")
            ax.set_title(ptitle, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        axes[row][0].set_ylabel(f"{r.fraction:.0%} observed", fontsize=10, rotation=0,
                                labelpad=55, va="center")
    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, location="bottom", fraction=0.03, pad=0.02, shrink=0.6)
        cbar.set_label("intensity (shared 1–99.5 percentile scale)", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=13)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figure: {output_path}", flush=True)
    return output_path


def make_eds_figure(orig_maps, per_fraction, elements, output_path, *,
                    title: str, electron_image=None, element_labels: dict | None = None,
                    dpi: int = 150, gamma: float = 0.7):
    """EDS comparison: electron banner + Original / Sparse / Rec per fraction.

    ``per_fraction`` is a list of dicts with keys ``fraction``,
    ``sparse_maps``, ``rec_maps`` and ``metrics`` (``{element: {...}}`` as
    built by :func:`main`).  Columns are elements with a shared
    per-element colour scale across every row.
    """
    _require_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    elements = list(elements)
    if not elements:
        raise ValueError(
            "make_eds_figure requires at least one element (got empty elements)."
        )
    element_labels = element_labels or {el: el for el in elements}
    has_electron = electron_image is not None and np.asarray(electron_image).size > 0
    n_block_rows = 1 + 2 * len(per_fraction)  # Original + (Sparse, Rec) each
    n_rows = n_block_rows + (1 if has_electron else 0)
    # Size panels from the maps' aspect so square/landscape maps fill their
    # cells instead of letterboxing in a fixed grid.
    ref_shape = np.asarray(orig_maps[elements[0]]).shape
    panel_w = 3.1
    panel_h = panel_w * ref_shape[0] / max(1, ref_shape[1])
    fig_w = panel_w * len(elements) + 0.8
    electron_h = 0.0
    if has_electron:
        e_shape = np.asarray(electron_image).shape
        electron_h = min(4.2, fig_w * e_shape[0] / max(1, e_shape[1]))
    height_ratios = ([electron_h / panel_h] if has_electron else []) \
        + [1.0] * n_block_rows
    fig_h = panel_h * n_block_rows + electron_h + 0.55 * n_rows + 1.8
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(n_rows, len(elements), height_ratios=height_ratios,
                          hspace=0.28, wspace=0.08, top=0.97, bottom=0.015,
                          left=0.015, right=0.99)
    row0 = 0
    if has_electron:
        ax_e = fig.add_subplot(gs[0, :])
        eimg = np.asarray(electron_image, dtype=np.float64)
        finite = eimg[np.isfinite(eimg)]
        vmin = float(np.percentile(finite, 1)) if finite.size else 0.0
        vmax = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        ax_e.imshow(eimg, cmap="gray", norm=PowerNorm(gamma=0.6, vmin=vmin, vmax=vmax),
                    origin="upper", interpolation="nearest", aspect="equal")
        ax_e.set_title("Electron image (in-file)", fontsize=11)
        ax_e.set_xticks([]); ax_e.set_yticks([])
        row0 = 1

    # Shared per-element scale across Original/Sparse/Reconstruction rows.
    norms, cmaps = {}, {}
    for el in elements:
        vmax = _robust_vmax(orig_maps[el], q=99.9)
        for pf in per_fraction:
            vmax = max(vmax, _robust_vmax(pf["sparse_maps"][el], q=99.9),
                       _robust_vmax(pf["rec_maps"][el], q=99.5))
        norms[el] = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
        cmaps[el] = _element_colormap(el)

    def _panel(r, c, el, img, ptitle):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(np.asarray(img), cmap=cmaps[el], norm=norms[el],
                  origin="upper", interpolation="nearest", aspect="equal")
        ax.set_title(ptitle, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        return ax

    for c, el in enumerate(elements):
        _panel(row0, c, el, orig_maps[el],
               f"{element_labels[el]}\nOriginal (scale max {norms[el].vmax:.3g})")
    r = row0 + 1
    for pf in per_fraction:
        frac = pf["fraction"]
        for c, el in enumerate(elements):
            m = pf["metrics"][el]
            _panel(r, c, el, pf["sparse_maps"][el],
                   f"{frac:.0%} sparse sample\n"
                   f"{_fmt_metrics(m['psnr_sparse'], m['ssim_sparse'])}")
        for c, el in enumerate(elements):
            m = pf["metrics"][el]
            _panel(r + 1, c, el, pf["rec_maps"][el],
                   f"{frac:.0%} reconstruction\n"
                   f"{_fmt_metrics(m['psnr_reconstruction'], m['ssim_reconstruction'])}")
        r += 2

    fig.suptitle(title, fontsize=13)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figure: {output_path}", flush=True)
    return output_path


# ---------------------------------------------------------------------------
# Input loading helpers
# ---------------------------------------------------------------------------

# crop_arg / apply_crop live in patches.py (next to crop_box) and are
# imported above; crop_arg remains available as
# bpfa_em.sparse_compare.crop_arg for backwards compatibility.


def _crop_electron_like(electron, full_shape, crop):
    """Crop an electron image to the EDS crop, allowing a different resolution."""
    if electron is None or crop is None:
        return electron
    electron = np.asarray(electron)
    ny, nx = full_shape
    (y0, y1), (x0, x1) = crop_box(crop, ny, nx)
    sy = electron.shape[0] / max(1, ny)
    sx = electron.shape[1] / max(1, nx)
    ey0, ey1 = round(y0 * sy), round(y1 * sy)
    ex0, ex1 = round(x0 * sx), round(x1 * sx)
    ey0, ex0 = max(0, ey0), max(0, ex0)
    ey1, ex1 = min(electron.shape[0], ey1), min(electron.shape[1], ex1)
    if ey1 <= ey0 or ex1 <= ex0:
        return electron
    return electron[ey0:ey1, ex0:ex1]


def _resolve_elements(path: Path, elements, slice_name: str) -> list:
    if elements:
        return list(elements)
    try:
        info = h5oina_info(path, slice_name=slice_name)
    except Exception:  # noqa: BLE001 - fall back to the garnet default below
        return list(_DEFAULT_ELEMENTS)
    wi = info.get("window_integral_elements") or {}
    if wi:
        tokens = []
        for sym, line in sorted(wi.items(), key=lambda kv: ATOMIC_NUMBER.get(kv[0], 999)):
            # ``line`` may join several line labels with "; " when an
            # element has both K and L Window Integral maps; emit one
            # token per distinct family so neither map is dropped.
            fams = []
            for part in str(line).split(";"):
                fam = line_family_from_line(part.strip())
                if fam is not None and fam not in fams:
                    fams.append(fam)
            if fams:
                tokens.extend(f"{sym}:{fam}" for fam in fams)
            else:
                tokens.append(sym)
        return tokens
    return list(_DEFAULT_ELEMENTS)


def _element_label(token: str) -> str:
    symbol, family = parse_element_token(token)
    try:
        energy, fam = element_energy(symbol, family)
    except ValueError:
        return symbol
    return f"{symbol} {fam}α ({energy:.3f} keV)"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None  # JSON has no inf/nan in strict parsers
    return obj


def _metrics_vs_original(orig, est, data_range=None) -> dict:
    return {"psnr": float(psnr(orig, est, data_range=data_range)),
            "ssim": float(ssim(orig, est, data_range=data_range))}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_sparse_compare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("input", help="image (TIFF/PNG/JPEG/...) or .h5oina EDS file")
    p.add_argument("--fractions", "--sparsities", dest="fractions", nargs="+",
                   type=float, metavar="FRACTION",
                   default=list(DEFAULT_FRACTIONS),
                   help="observed fractions to compare, as fractions in (0, 1]: "
                        "e.g. --fractions 0.02 0.03 0.05 runs 2%%, 3%% and 5%% observed "
                        f"(default: {' '.join(f'{f:g}' for f in DEFAULT_FRACTIONS)})")
    p.add_argument("--mask-mode", choices=["spatial", "spatial-independent", "voxel"],
                   default="spatial",
                   help="spatial: same pixel mask in every channel (default); "
                        "spatial-independent: per-channel pixel masks; voxel: per-voxel")
    p.add_argument("--elements", nargs="+", default=None,
                   help=".h5oina only: elements for window integrals, e.g. C O Si Al "
                        "or Fe:L (default: the file's Window Integral elements, else C O Si Al)")
    # default=None marks "not supplied" so the flag can be rejected
    # on non-h5oina input instead of silently ignored; the effective
    # default (0.05 keV) is resolved in run().
    p.add_argument("--half-width", type=float, default=None,
                   help=".h5oina only: element window half-width in keV (default 0.05)")
    p.add_argument("--slice", default="1", help=".h5oina slice name (default 1)")
    p.add_argument("--crop", type=crop_arg, default=None,
                   help="int square top-left crop, or y0,y1,x0,x1 (quick tests)")
    p.add_argument("--page", type=int, default=0,
                   help="page/frame for multi-page TIFFs (default 0)")
    p.add_argument("--patch-size", type=int, default=None,
                   help="BPFA-EM patch size (default: 8 for images, 4 for EDS cubes)")
    p.add_argument("--step", type=int, default=None,
                   help="patch-origin stride (default: patch_size // 2)")
    p.add_argument("--K", type=int, default=64, help="dictionary size (default 64)")
    p.add_argument("--epochs", type=int, default=2, dest="n_epochs",
                   help="BPFA-EM epochs per fraction (default 2)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--sigma", type=float, default=None,
                   help="noise std in RMS units (default: 0.1 images, 0.5 EDS)")
    p.add_argument("--max-atoms", type=int, default=None,
                   help="sparse-coding support cap (default: none for images, 12 for EDS)")
    p.add_argument("--per-channel-scale", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="scale each channel by its observed RMS before fitting "
                        "(default on; matters for EDS cubes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.7,
                   help="display PowerNorm gamma (default 0.7)")
    p.add_argument("--dpi", type=int, default=None,
                   help="figure dpi (default: 180 images, 150 EDS)")
    p.add_argument("--output", default=None,
                   help="figure path (default: figures/<stem>_sparse_sampling_comparison.png)")
    p.add_argument("--summary", default=None,
                   help="summary JSON path (default: next to the figure)")
    p.add_argument("--no-summary", action="store_true", help="do not write the summary JSON")
    p.add_argument("--save-arrays", action="store_true",
                   help="also save original/sparse/reconstruction arrays (.npz next to the figure)")
    p.add_argument("--no-electron-panel", action="store_true",
                   help=".h5oina only: do not show the in-file electron image")
    p.add_argument("--verbose", action="store_true", help="BPFA-EM per-batch logging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sparse_sampling_comparison",
        description="BPFA-EM sparse-sampling sweep (2/5/10/20/30%% observed) "
                    "for an image or a .h5oina EDS cube, with PSNR/SSIM figure.",
    )
    add_sparse_compare_args(parser)
    return parser


def _resolve_model_params(args, is_eds: bool) -> dict:
    patch_size = args.patch_size if args.patch_size is not None else (4 if is_eds else 8)
    step = args.step if args.step is not None else max(1, patch_size // 2)
    sigma = args.sigma if args.sigma is not None else (0.5 if is_eds else 0.1)
    max_atoms = args.max_atoms if args.max_atoms is not None else (12 if is_eds else None)
    return {
        "K": args.K, "patch_size": patch_size, "step": step,
        "batch_size": args.batch_size, "n_epochs": args.n_epochs,
        "sigma": sigma, "max_atoms": max_atoms, "verbose": args.verbose,
    }


def run(args, parser=None) -> int:
    """Execute a parsed ``sparse-compare`` invocation; returns 0."""
    def _error(msg):
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    fractions = sorted({float(f) for f in args.fractions})
    if not fractions or any(not 0.0 < f <= 1.0 for f in fractions):
        _error("--fractions/--sparsities values must be fractions in (0, 1] "
               "(e.g. 0.1 for 10% observed)")
    if args.patch_size is not None and args.patch_size < 1:
        _error("--patch-size must be >= 1")
    if args.step is not None and args.step < 1:
        _error("--step must be >= 1")
    if args.K < 1 or args.n_epochs < 1 or args.batch_size < 1:
        _error("--K, --epochs and --batch-size must be >= 1")
    if args.max_atoms is not None and args.max_atoms < 1:
        _error("--max-atoms must be >= 1")
    if args.max_atoms is not None and args.max_atoms > args.K:
        _error(f"--max-atoms must be <= --K ({args.K}), got {args.max_atoms}")
    if args.sigma is not None and not (np.isfinite(args.sigma) and args.sigma > 0):
        _error("--sigma must be positive and finite")
    if args.half_width is not None and (
        not np.isfinite(args.half_width) or args.half_width <= 0
    ):
        _error("--half-width must be positive and finite")
    half_width = 0.05 if args.half_width is None else args.half_width
    if not np.isfinite(args.gamma) or args.gamma <= 0:
        _error("--gamma must be positive and finite")
    if args.dpi is not None and args.dpi < 1:
        _error("--dpi must be >= 1")
    if args.seed < 0 or args.page < 0:
        _error("--seed and --page must be >= 0")

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")
    is_eds = input_path.suffix.lower() == ".h5oina"
    params = _resolve_model_params(args, is_eds)
    if params["step"] > params["patch_size"]:
        _error("--step must be <= --patch-size (larger strides leave uncovered pixels)")
    dpi = args.dpi if args.dpi is not None else (150 if is_eds else 180)
    frac_desc = ", ".join(f"{f:.0%}" for f in fractions)
    t_start = time.perf_counter()

    if not is_eds and (args.elements or args.no_electron_panel
                       or args.half_width is not None):
        _error("--elements/--no-electron-panel/--half-width are only valid "
               "for .h5oina input")
    if not is_eds and args.slice != "1":
        _error("--slice is only valid for .h5oina input")
    if is_eds and args.page != 0:
        _error("--page is only valid for image input")

    cube = None
    electron = None
    windows: dict[str, list[int]] = {}
    elements: list = []
    symbols: list[str] = []
    if is_eds:
        elements = _resolve_elements(input_path, args.elements, args.slice)
        print(f"loading EDS cube {input_path} (elements {elements}) ...", flush=True)
        cube = load_h5oina(input_path, elements=elements,
                           half_width_kev=half_width, crop=args.crop,
                           slice_name=args.slice)
        data = cube.data
        # The integration windows must use the same half-width as the
        # extraction above, not element_windows' 0.05 keV default.
        windows = cube.element_windows(elements, half_width_kev=half_width)
        symbols = list(windows)
        if not args.no_electron_panel:
            try:
                electron = load_h5oina_electron_image(input_path, slice_name=args.slice)
            except Exception as exc:  # noqa: BLE001 - electron panel is best-effort
                print(f"WARNING: could not load electron image ({exc}); continuing without it",
                      flush=True)
                electron = None
            if electron is not None:
                full_shape = cube.metadata.get("y_cells"), cube.metadata.get("x_cells")
                if all(isinstance(v, (int, np.integer)) for v in full_shape):
                    electron = _crop_electron_like(electron, tuple(full_shape), args.crop)
        print(f"EDS cube {data.shape} channels={cube.channel_indices} "
              f"windows={ {e: len(v) for e, v in windows.items()} } "
              f"electron={'yes' if electron is not None else 'none'}", flush=True)
    else:
        print(f"loading image {input_path} ...", flush=True)
        data = apply_crop(load_image(input_path, page=args.page), args.crop)
        print(f"image {data.shape}", flush=True)

    if params["patch_size"] > min(data.shape[0], data.shape[1]):
        _error(f"patch size {params['patch_size']} exceeds image dimensions {data.shape[:2]}")

    print(f"BPFA-EM sweep: fractions {frac_desc} observed, mask={args.mask_mode}, "
          f"K={params['K']} patch={params['patch_size']} step={params['step']} "
          f"epochs={params['n_epochs']} sigma={params['sigma']} "
          f"max_atoms={params['max_atoms']}", flush=True)
    results = run_sparse_sampling_sweep(
        data, fractions, mask_mode=args.mask_mode, seed=args.seed,
        per_channel_scale=args.per_channel_scale, model_params=params,
    )

    output = Path(args.output) if args.output else Path(
        "figures") / f"{input_path.stem}_sparse_sampling_comparison.png"
    title_tail = (f"patch={params['patch_size']} step={params['step']} K={params['K']} "
                  f"epochs={params['n_epochs']} sigma={params['sigma']:g} "
                  f"seed={args.seed} mask={args.mask_mode}")
    summary: dict = {
        "input": str(input_path), "format": "h5oina" if is_eds else input_path.suffix.lower().lstrip("."),
        "fractions_requested": fractions, "mask_mode": args.mask_mode,
        "model": {k: params[k] for k in ("K", "patch_size", "step", "batch_size",
                                         "n_epochs", "sigma", "max_atoms")},
        "per_channel_scale": bool(args.per_channel_scale),
        "seed": args.seed, "gamma": args.gamma, "dpi": dpi,
        "figure": str(output), "per_fraction": [],
    }
    arrays: dict = {}

    if is_eds:
        orig_maps = cube.integrate_maps(elements, half_width_kev=half_width)
        labels = {el: _element_label(next(t for t in elements
                                           if parse_element_token(t)[0] == el))
                  for el in symbols}
        per_fraction = []
        for r in results:
            sparse_maps = integrate_maps_from_cube(
                r.sparse if r.sparse.ndim == 3 else r.sparse[:, :, None], windows)
            rec_maps = integrate_maps_from_cube(
                r.reconstruction if r.reconstruction.ndim == 3 else r.reconstruction[:, :, None],
                windows)
            elem_metrics = {}
            for el in symbols:
                dr = float(np.ptp(orig_maps[el])) or None
                elem_metrics[el] = {
                    "sparse": _metrics_vs_original(orig_maps[el], sparse_maps[el], dr),
                    "reconstruction": _metrics_vs_original(orig_maps[el], rec_maps[el], dr),
                    "orig_total": float(np.sum(orig_maps[el])),
                    "sparse_total": float(np.sum(sparse_maps[el])),
                    "reconstruction_total": float(np.sum(rec_maps[el])),
                }
            per_fraction.append({
                "fraction": r.fraction, "sparse_maps": sparse_maps,
                "rec_maps": rec_maps,
                "metrics": {el: {
                    "psnr_sparse": elem_metrics[el]["sparse"]["psnr"],
                    "ssim_sparse": elem_metrics[el]["sparse"]["ssim"],
                    "psnr_reconstruction": elem_metrics[el]["reconstruction"]["psnr"],
                    "ssim_reconstruction": elem_metrics[el]["reconstruction"]["ssim"],
                } for el in symbols},
            })
            summary["per_fraction"].append({
                "fraction": r.fraction, "actual_fraction": r.actual_fraction,
                "observed_count": r.observed_count, "total_count": r.total_count,
                "elapsed_s": r.elapsed_s, "active_atoms": r.active_atoms,
                "channel_scale": r.channel_scale,
                "cube_psnr_sparse": r.psnr_sparse,
                "cube_psnr_reconstruction": r.psnr_reconstruction,
                "elements": elem_metrics,
            })
            if args.save_arrays:
                for el in symbols:
                    # :g (not :.2f) so close fractions (0.099 vs 0.10,
                    # 0.001 vs 0.002) do not collide on the same key.
                    arrays[f"sparse_{r.fraction:g}_{el}"] = sparse_maps[el]
                    arrays[f"rec_{r.fraction:g}_{el}"] = rec_maps[el]
        if args.save_arrays:
            for el in symbols:
                arrays[f"orig_{el}"] = orig_maps[el]
            if electron is not None:
                arrays["electron"] = np.asarray(electron)
            if cube.energies_kev is not None:
                arrays["energies_kev"] = cube.energies_kev
            if cube.channel_indices is not None:
                arrays["channel_indices"] = cube.channel_indices
        summary.update({
            "elements": elements, "element_symbols": symbols,
            "half_width_kev": half_width, "cube_shape": list(cube.data.shape),
            "channel_indices": [int(c) for c in cube.channel_indices]
            if cube.channel_indices is not None else None,
            "windows_cube_positions": {e: [int(i) for i in idx] for e, idx in windows.items()},
            "has_electron_image": electron is not None,
        })
        title = (f"{input_path.name} — BPFA-EM sparse-sampling comparison\n"
                 f"window integrals: {', '.join(labels[e] for e in symbols)} | "
                 f"observed {frac_desc} | {title_tail}")
        make_eds_figure(orig_maps, per_fraction, symbols, output, title=title,
                        electron_image=electron, element_labels=labels,
                        dpi=dpi, gamma=args.gamma)
    else:
        metrics = []
        for r in results:
            m = {"psnr_sparse": r.psnr_sparse, "ssim_sparse": float(ssim(data, r.sparse)),
                 "psnr_reconstruction": r.psnr_reconstruction,
                 "ssim_reconstruction": float(ssim(data, r.reconstruction))}
            metrics.append(m)
            summary["per_fraction"].append({
                "fraction": r.fraction, "actual_fraction": r.actual_fraction,
                "observed_count": r.observed_count, "total_count": r.total_count,
                "elapsed_s": r.elapsed_s, "active_atoms": r.active_atoms,
                "channel_scale": r.channel_scale, **m,
            })
            if args.save_arrays:
                key = f"{r.fraction:g}"
                arrays[f"sparse_{key}"] = r.sparse
                arrays[f"rec_{key}"] = r.reconstruction
                arrays[f"mask_{key}"] = r.mask
        if args.save_arrays:
            arrays["orig"] = np.asarray(data)
        summary["image_shape"] = list(np.asarray(data).shape)
        title = (f"{input_path.name} — BPFA-EM sparse-sampling comparison\n"
                 f"observed {frac_desc} | {title_tail}")
        make_image_figure(data, results, output, title=title, metrics=metrics,
                          dpi=dpi, gamma=args.gamma)

    print("\nsummary (fraction observed: PSNR/SSIM of reconstruction vs original)")
    for pf in summary["per_fraction"]:
        if is_eds:
            for el in symbols:
                m = pf["elements"][el]["reconstruction"]
                print(f"  {pf['fraction']:.0%} {el}: PSNR {_fmt_db(m['psnr'])} "
                      f"SSIM {m['ssim']:.3f}" if m["ssim"] is not None else
                      f"  {pf['fraction']:.0%} {el}: PSNR {_fmt_db(m['psnr'])} SSIM n/a")
        else:
            print(f"  {pf['fraction']:.0%}: PSNR {_fmt_db(pf['psnr_reconstruction'])} "
                  f"SSIM {pf['ssim_reconstruction']:.3f}")

    summary["total_time_s"] = time.perf_counter() - t_start
    if not args.no_summary:
        summary_path = Path(args.summary) if args.summary else \
            output.with_name(f"{input_path.stem}_sparse_sampling_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(_jsonable(summary), indent=2))
        print(f"saved summary: {summary_path}", flush=True)
    if args.save_arrays and arrays:
        arrays_path = output.with_name(f"{input_path.stem}_sparse_sampling_maps.npz")
        np.savez_compressed(arrays_path, **arrays)
        print(f"saved arrays: {arrays_path}", flush=True)
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args, parser)


if __name__ == "__main__":
    raise SystemExit(main())
