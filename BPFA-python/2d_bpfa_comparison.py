#!/usr/bin/env python
"""Reconstruct a 2-D image with BPFA at several random-mask sparsities.

Originally written for the 10 kV SEM electron image; now general: any
2-D grayscale or colour image readable by Pillow (TIFF, PNG, JPEG, BMP,
GIF, WebP, PGM/PPM), by tifffile, from a ``.npy`` array, or a HyperSpy
``.hspy`` signal image can be used.

For each requested sparsity (default 2%, 5%, 10%, 20%, 30% of pixels
observed; the same spatial mask applies to all colour channels) BPFA
reconstructs the image, and a comparison figure is saved showing the
original and every reconstruction (full frame + centre crop), annotated
with PSNR values.  Colour images are reconstructed as 3-band cubes.

Examples
--------
    # Colour TIFF
    .venv/bin/python BPFA-python/2d_bpfa_comparison.py \
        --input path/to/photo.tiff --output figures/photo_bpfa_masks.png

    # Grayscale PNG, custom sparsities / settings, GPU
    .venv/bin/python BPFA-python/2d_bpfa_comparison.py \
        --input path/to/image.png --sparsities 0.05 0.30 \
        --iter 20 --K 64 --device gpu

    # Original use case: HyperSpy electron image (the default input)
    .venv/bin/python BPFA-python/2d_bpfa_comparison.py
"""

from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # Preferred: the optimised sampler (same folder as this script).
    import bpfa_fast as _bpfa_fast

    bpfa = _bpfa_fast.bpfa
except Exception:  # noqa: BLE001 - fall back to the reference implementation
    sys.path.insert(0, str(REPO_ROOT / "BPFA-dep"))
    from bpfa import bpfa  # noqa: E402

from generate_random_mask import generate_random_mask  # noqa: E402


DEFAULT_INPUT = (
    "h5py/EmilysGarnet/"
    "EmilysGarnet Emily's  Garnet 10kv 3 Map Data 9_electron.hspy"
)


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def _as_image_array(arr: np.ndarray, page: int, allow_stack: bool = True) -> np.ndarray:
    """Normalise a loaded array to (y, x) grayscale or (y, x, 3) colour.

    ``allow_stack`` permits interpreting a 3-D array whose last axis is
    not a colour axis as a stack of grayscale pages (``arr[page]``).
    HyperSpy spectrum images pass ``allow_stack=False`` so a misdirected
    EDS cube raises instead of silently becoming a bogus grayscale row.
    """
    arr = np.asarray(arr)
    # Drop singleton dimensions (but keep a trailing colour axis).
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
        if not allow_stack:
            raise ValueError(
                f"Expected a 2-D image signal, got data shape {arr.shape} "
                f"(last axis of {arr.shape[-1]} is neither a colour axis nor "
                f"a singleton). For spectrum images use h5oina_reconstruct.py "
                f"or SEM-EDS.py instead."
            )
        # Stack of grayscale pages (e.g. multi-page TIFF via tifffile).
        if 0 <= page < arr.shape[0]:
            return arr[page].astype(np.float32)
        raise ValueError(
            f"Array shape {arr.shape}: page {page} out of range for a "
            f"{arr.shape[0]}-page stack."
        )
    raise ValueError(f"Expected a 2-D grayscale or (y, x, 3) colour image, got shape {arr.shape}.")


def load_image(path: str | Path, page: int = 0) -> np.ndarray:
    """Load a grayscale or colour 2-D image from common file formats.

    Supports HyperSpy ``.hspy``/``.h5`` files, ``.npy`` arrays, and any
    image format Pillow can read (TIFF, PNG, JPEG, BMP, GIF, WebP, ...),
    with tifffile as a fallback for TIFF stacks.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")
    suffix = path.suffix.lower()

    if suffix in (".hspy", ".h5", ".hdf5"):
        import hyperspy.api as hs

        signal = hs.load(str(path))
        try:
            data = np.asarray(signal.data)
        finally:
            del signal
        return _as_image_array(data, page, allow_stack=False)

    if suffix == ".npy":
        return _as_image_array(np.load(str(path)), page)

    # Pillow path (TIFF/PNG/JPEG/BMP/GIF/WebP/PGM/PPM/...).
    try:
        from PIL import Image

        with Image.open(str(path)) as img:
            n_frames = getattr(img, "n_frames", 1)
            if page:
                if page >= n_frames:
                    raise ValueError(f"Page {page} out of range for {n_frames}-page image.")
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
    except Exception as pil_exc:  # noqa: BLE001 - try tifffile next
        try:
            import tifffile

            arr = tifffile.imread(str(path))
        except Exception as tif_exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not load image {path} with Pillow ({pil_exc}) or tifffile ({tif_exc})."
            ) from tif_exc
        return _as_image_array(arr, page)


# ---------------------------------------------------------------------------
# BPFA runs
# ---------------------------------------------------------------------------

def psnr(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Peak signal-to-noise ratio in dB (2-D spatial mask allowed)."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if mask is None:
        err = ref - est
    else:
        m = np.asarray(mask, dtype=bool)
        err = ref[m] - est[m]
    mse = float(np.mean(err * err))
    if mse == 0:
        return float("inf")
    peak = float(np.max(ref) - np.min(ref))
    if peak == 0:
        peak = 1.0
    return 20.0 * np.log10(peak) - 10.0 * np.log10(mse)


def _bpfa_kwargs(**kwargs):
    """Drop kwargs the active ``bpfa`` callable does not accept (e.g. device)."""
    try:
        params = inspect.signature(bpfa).parameters
    except (TypeError, ValueError):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params or "VAR_KEYWORD" in params}


def run_one(
    image: np.ndarray,
    sparsity: float,
    *,
    patch_size: int,
    n_iter: int,
    K: int,
    step: int,
    omega: float,
    seed: int,
    device: str = "cpu",
):
    """Generate a spatial mask at the given sparsity and run BPFA."""
    mask = generate_random_mask(image.shape[:2], sparsity, seed=seed)
    observed = int(mask.sum())
    total = int(mask.size)
    print(
        f"\n=== sparsity {sparsity:.0%} ({observed}/{total} pixels observed) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    rec, losses = bpfa(
        image,
        mask,
        patch_size=patch_size,
        n_iter=n_iter,
        K=K,
        step=step,
        omega=omega,
        rng=np.random.default_rng(seed),
        return_losses=True,
        **_bpfa_kwargs(device=device),
    )
    elapsed = time.perf_counter() - t0
    rec = np.asarray(rec, dtype=np.float32)
    full_psnr = psnr(image, rec)
    masked_psnr = psnr(image, rec, mask)
    missing_psnr = psnr(image, rec, ~mask)
    print(
        f"done in {elapsed:.1f}s | PSNR full={full_psnr:.2f} dB "
        f"observed={masked_psnr:.2f} dB missing={missing_psnr:.2f} dB",
        flush=True,
    )
    return {
        "sparsity": sparsity,
        "mask": mask,
        "reconstruction": rec,
        "losses": np.asarray(losses, dtype=float),
        "elapsed_s": elapsed,
        "psnr_full": full_psnr,
        "psnr_observed": masked_psnr,
        "psnr_missing": missing_psnr,
        "observed_count": observed,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _display_transforms(image: np.ndarray):
    """Per-channel (lo, hi) robust display ranges from the original image."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 3:
        los, his = [], []
        for c in range(img.shape[2]):
            ch = img[:, :, c]
            finite = ch[np.isfinite(ch)]
            lo = float(np.percentile(finite, 1)) if finite.size else 0.0
            hi = float(np.percentile(finite, 99.5)) if finite.size else 1.0
            if hi <= lo:
                hi = lo + 1.0
            los.append(lo); his.append(hi)
        return np.array(los), np.array(his)
    finite = img[np.isfinite(img)]
    lo = float(np.percentile(finite, 1)) if finite.size else 0.0
    hi = float(np.percentile(finite, 99.5)) if finite.size else 1.0
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def _to_display(img: np.ndarray, lo, hi, gamma: float = 0.7):
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        return np.clip((img - lo) / (hi - lo), 0.0, 1.0) ** gamma
    return img  # grayscale keeps its value range with vmin/vmax below


def make_comparison_figure(
    image: np.ndarray,
    results: list[dict],
    output_path: str | Path,
    *,
    title: str,
    dpi: int = 180,
    gamma: float = 0.7,
):
    """Save a 2-row comparison: full frame + centre crop, per sparsity."""
    image = np.asarray(image)
    is_color = image.ndim == 3
    lo, hi = _display_transforms(image)

    panels = [("Original", image, None)] + [
        (f"{r['sparsity']:.0%} mask\nPSNR {r['psnr_full']:.2f} dB", r["reconstruction"], r["sparsity"])
        for r in results
    ]

    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 7.0), constrained_layout=True)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, (label, img, sparsity) in enumerate(panels):
        for row in range(2):
            ax = axes[row, col]
            if row == 0:
                view = img
                panel_title = label
            else:
                h, w = img.shape[:2]
                ch, cw = min(384, h), min(512, w)
                y0 = (h - ch) // 2
                x0 = (w - cw) // 2
                view = img[y0 : y0 + ch, x0 : x0 + cw]
                panel_title = "center crop" if col == 0 else f"crop ({sparsity:.0%})"
            disp = _to_display(view, lo, hi, gamma=gamma)
            if is_color:
                ax.imshow(disp, interpolation="nearest")
            else:
                ax.imshow(disp, cmap="gray",
                          norm=PowerNorm(gamma=gamma, vmin=lo, vmax=hi),
                          interpolation="nearest")
            ax.set_title(panel_title, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=13)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output_path}", flush=True)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DEFAULT_INPUT,
                        help="2-D grayscale or colour image (TIFF/PNG/JPEG/NPY/HSPY; default: Map Data 9 electron image)")
    parser.add_argument("--page", type=int, default=0,
                        help="Page/frame for multi-page TIFFs (default: 0)")
    parser.add_argument("--output", default=None,
                        help="Figure path (default: figures/<input stem>_bpfa_mask_comparison.png)")
    parser.add_argument(
        "--sparsities",
        nargs="+",
        type=float,
        default=[0.02, 0.05, 0.10, 0.20, 0.30],
        help="Mask fractions (0.05 = 5%% observed)",
    )
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--iter", type=int, default=30, dest="n_iter")
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--gamma", type=float, default=0.7,
                        help="Display PowerNorm gamma shared by original/reconstructions (default: 0.7)")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--crop", type=int, default=None,
                        help="Optional square top-left crop in pixels, for quick tests")
    args = parser.parse_args()

    print(f"Loading {args.input}", flush=True)
    image = load_image(args.input, page=args.page)
    if args.crop:
        image = np.ascontiguousarray(image[: args.crop, : args.crop])
    is_color = image.ndim == 3
    print(
        f"Image shape={image.shape} dtype={image.dtype} "
        f"({'colour RGB' if is_color else 'grayscale'})",
        flush=True,
    )

    results = []
    for sparsity in args.sparsities:
        # Use a distinct but deterministic seed per sparsity so masks differ.
        run_seed = args.seed + int(round(sparsity * 1000))
        results.append(
            run_one(
                image,
                sparsity,
                patch_size=args.patch_size,
                n_iter=args.n_iter,
                K=args.K,
                step=args.step,
                omega=args.omega,
                seed=run_seed,
                device=args.device,
            )
        )

    output = args.output or f"figures/{Path(args.input).stem}_bpfa_mask_comparison.png"
    title = (
        "BPFA reconstruction vs random-mask sparsity\n"
        f"{Path(args.input).name} | patch={args.patch_size} K={args.K} "
        f"iter={args.n_iter} step={args.step} device={args.device}"
    )
    make_comparison_figure(image, results, output, title=title, dpi=args.dpi, gamma=args.gamma)

    print("\nSummary")
    print("sparsity  observed   PSNR_full(dB)  PSNR_missing(dB)  time(s)")
    for r in results:
        print(
            f"{r['sparsity']:>7.0%}  {r['observed_count']:>9d}  "
            f"{r['psnr_full']:>13.2f}  {r['psnr_missing']:>16.2f}  {r['elapsed_s']:>7.1f}"
        )


if __name__ == "__main__":
    main()
