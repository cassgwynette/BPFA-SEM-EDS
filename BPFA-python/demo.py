"""
demo.py
-------
End-to-end demonstration of the BPFA reconstruction pipeline (Python port of
MATLAB `Demo.m`).

Run from the repository root:

    python demo.py                       # synthetic data, full-band case
    python demo.py --mask-ratio 0.05     # 5% of pixels sampled
    python demo.py --band-ratio 0.8      # 20% of bands also missing (GP path)
"""

import argparse
import time

import numpy as np

from bpfa import bpfa, cov_matrix, vectorize_patch, missing_band, bpfa_gp, \
    gp_predict, inpainting_output


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------

def compute_psnr(rec: np.ndarray, ref: np.ndarray, maxval: float | None = None) -> float:
    """Peak signal-to-noise ratio (matching MATLAB Demo.m: 20*log10(max/sqrt(MSE)))."""
    if maxval is None:
        maxval = ref.max()
    mse = np.mean((rec - ref) ** 2)
    return 20.0 * np.log10(maxval / np.sqrt(mse))


def make_synthetic_hsi(n1=48, n2=48, n_band=24, n_end=3, rng=None):
    """Create a synthetic hyperspectral image from smooth spatial maps ×
    smooth spectra (low-rank, spectrally smooth — ideal for BPFA+GP)."""
    if rng is None:
        rng = np.random.default_rng(0)

    # Smooth endmember spectra (random cumulative walks, normalised)
    bands = np.arange(n_band)
    spectra = np.stack([
        np.exp(-0.5 * ((bands - rng.uniform(0, n_band)) / (n_band / 4)) ** 2)
        + 0.5 * np.exp(-0.5 * ((bands - rng.uniform(0, n_band)) / (n_band / 8)) ** 2)
        for _ in range(n_end)
    ])
    spectra /= spectra.max(axis=1, keepdims=True)

    # Smooth spatial abundance maps (random low-frequency fields)
    maps = np.stack([
        _smooth_field(n1, n2, rng)
        for _ in range(n_end)
    ])

    hsi = np.zeros((n1, n2, n_band))
    for k in range(n_end):
        hsi += maps[k][:, :, None] * spectra[k][None, None, :]
    hsi += 0.01 * rng.standard_normal(hsi.shape)  # small noise
    return hsi, bands + 1.0


def _smooth_field(n1, n2, rng, n_coeff=6):
    """Random smooth 2-D field built from a few low-frequency cosines."""
    y = np.zeros((n1, n2))
    x1 = np.linspace(0, 1, n1)
    x2 = np.linspace(0, 1, n2)
    for _ in range(n_coeff):
        f1 = rng.integers(1, 4)
        f2 = rng.integers(1, 4)
        y += rng.uniform(-1, 1) * np.cos(2 * np.pi * (f1 * x1[:, None] + f2 * x2[None, :]))
    y -= y.min()
    if y.max() > 0:
        y /= y.max()
    return y


# --------------------------------------------------------------------------
# Demo pipeline (mirrors Demo.m)
# --------------------------------------------------------------------------

def run_demo(args):
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------
    # Load / generate data
    # ------------------------------------------------------------------
    if args.data:
        from scipy.io import loadmat
        print(f"Loading {args.data} ...")
        mat = loadmat(args.data)
        R1 = mat["R1"].astype(float)
        n1, n2, n_band = R1.shape
        wavelength = np.arange(1, n_band + 1, dtype=float)
        if args.wvl:
            wvl = np.loadtxt(args.wvl, dtype=int)
            band_ind = wvl[:, 3] != 0
            wavelength = wvl[band_ind, 1].astype(float)
            R1 = R1[:, :, band_ind]
            n1, n2, n_band = R1.shape
    else:
        print("Generating synthetic HSI ...")
        R1, wavelength = make_synthetic_hsi(
            n1=args.n1, n2=args.n2, n_band=args.n_band, rng=rng
        )
        n1, n2, n_band = R1.shape

    print(f"Image: {n1} x {n2} x {n_band} bands")
    image0 = R1.copy()

    # ------------------------------------------------------------------
    # Parameters (defaults follow Demo.m)
    # ------------------------------------------------------------------
    data_ratio = args.mask_ratio     # fraction of pixels sampled
    band_ratio = args.band_ratio     # fraction of bands kept
    patch_size = args.patch_size
    omega = args.omega if args.omega is not None else max(float(n_band), 1.0)
    K = args.K
    n_iter = args.iter

    # Random pixel-sampling mask
    mask = rng.random((n1, n2)) < data_ratio

    # ------------------------------------------------------------------
    # Branch 1: full-band reconstruction (BandRatio == 1)
    # ------------------------------------------------------------------
    if band_ratio >= 1.0:
        print("\n=== Full-band inpainting ===")
        rec_image = bpfa(
            R1, mask, patch_size,
            n_iter=n_iter, K=K, step=args.step, omega=omega, rng=rng,
        )
        psnr = compute_psnr(rec_image, image0)
        print(f"\nPSNR: {psnr:.2f} dB")
        if args.out:
            np.savez(args.out, Xhat=rec_image, psnr=psnr, mask=mask)
            print(f"Saved reconstruction to {args.out}")

    # ------------------------------------------------------------------
    # Branch 2: missing-band reconstruction via GP prediction
    # ------------------------------------------------------------------
    else:
        print(f"\n=== Missing-band reconstruction (BandRatio={band_ratio}) ===")
        t0 = time.perf_counter()

        # Vectorise patches
        X, Index, Itab, Jtab = vectorize_patch(R1, mask, patch_size, args.step)

        # Withhold (1 - band_ratio) of the bands
        X_obs, Index_obs, MissIndex = missing_band(
            band_ratio, n_band, patch_size, X, Index, rng=rng
        )

        # GP covariance matrices
        R, Ron, Rn = cov_matrix(wavelength, omega, patch_size, MissIndex)

        # Gibbs sampler on observed bands
        A, S, Z, tao, _losses = bpfa_gp(
            X_obs, Index_obs, R, K, patch_size, n_iter, rng=rng
        )

        # Predict atoms for missing bands and reconstruct
        A_pre = gp_predict(A, R, Ron, Rn, tao, patch_size, K)

        rec_missing = inpainting_output(
            A_pre @ (Z * S).T, patch_size, n1, n2, Itab, Jtab
        )
        rec_image = inpainting_output(
            A @ (Z * S).T, patch_size, n1, n2, Itab, Jtab
        )

        # PSNR on observed vs missing bands
        band_miss = MissIndex[:n_band]  # one flag per band
        img_obs = image0[:, :, ~band_miss]
        img_miss = image0[:, :, band_miss]

        psnr_obs = compute_psnr(rec_image, img_obs)
        psnr_miss = compute_psnr(rec_missing, img_miss)
        print(f"\nPSNR (observed bands):  {psnr_obs:.2f} dB")
        print(f"PSNR (missing bands):   {psnr_miss:.2f} dB")

        if args.out:
            np.savez(
                args.out,
                Xhat=rec_image, Xhat_missing=rec_missing,
                psnr_obs=psnr_obs, psnr_miss=psnr_miss, mask=mask,
            )
            print(f"Saved reconstruction to {args.out}")

        rec_image = rec_image  # for optional plotting below

    # ------------------------------------------------------------------
    # Optional plot
    # ------------------------------------------------------------------
    if not args.no_plot:
        try:
            import matplotlib.pyplot as plt
            band = min(5, image0.shape[2] - 1)
            maxval = image0.max()
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            im0 = axes[0].imshow(image0[:, :, band], vmin=0, vmax=maxval)
            axes[0].set_title("Original")
            plt.colorbar(im0, ax=axes[0])
            im1 = axes[1].imshow(rec_image[:, :, band], vmin=0, vmax=maxval)
            axes[1].set_title("Restored")
            plt.colorbar(im1, ax=axes[1])
            plt.tight_layout()
            plt.show()
        except ImportError:
            print("matplotlib not available — skipping plot")


def main():
    p = argparse.ArgumentParser(description="BPFA demo (Python port of Demo.m)")
    p.add_argument("--data", type=str, default=None,
                   help="Path to .mat file containing variable R1 (n1 x n2 x nBand)")
    p.add_argument("--wvl", type=str, default=None,
                   help="Path to URBAN.wvl (4-column wavelength info)")
    p.add_argument("--n1", type=int, default=48, help="Synthetic image height")
    p.add_argument("--n2", type=int, default=48, help="Synthetic image width")
    p.add_argument("--n-band", type=int, default=24, dest="n_band",
                   help="Synthetic number of bands")
    p.add_argument("--mask-ratio", type=float, default=0.10,
                   help="Fraction of pixels sampled (DataRatio in Demo.m)")
    p.add_argument("--band-ratio", type=float, default=1.0,
                   help="Fraction of bands kept; <1 enables the missing-band GP path")
    p.add_argument("--patch-size", type=int, default=2,
                   help="Spatial patch size (typical 2 or 4)")
    p.add_argument("--omega", type=float, default=None,
                   help="GP length-scale (defaults to number of bands)")
    p.add_argument("--K", type=int, default=32, help="Dictionary size")
    p.add_argument("--iter", type=int, default=30, dest="iter",
                   help="Number of Gibbs iterations")
    p.add_argument("--step", type=int, default=1, help="Patch stride")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument("--out", type=str, default=None, help="Output .npz path")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
