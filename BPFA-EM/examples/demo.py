#!/usr/bin/env python
"""Self-contained demo: inpaint a synthetic image and an EDS-like cube.

    python examples/demo.py [--output-dir DIR]

No external data or downloads are needed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running from a fresh clone without installing the package
# (same accommodation as examples/sparse_sampling_comparison.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bpfa_em import BPFAEM, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=".")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:96, 0:96]
    image = 120 + 45 * np.sin(xx / 6.0) * np.cos(yy / 8.0)
    image += 35 * np.exp(-(((xx - 30) ** 2 + (yy - 35) ** 2) / 40.0))
    image[60:80, 15:30] += 55
    image += rng.normal(0, 1.5, size=image.shape)

    mask = rng.random(image.shape) < 0.25
    model = BPFAEM(K=64, patch_size=8, batch_size=512, n_epochs=2, seed=0, verbose=True)
    rec = model.fit_reconstruct(image, mask).reconstruction
    print(f"image: masked PSNR={psnr(image, np.where(mask, image, 0)):.2f} dB -> "
          f"BPFA-EM PSNR={psnr(image, rec):.2f} dB")

    # EDS-like cube: 4 energy channels with element-like spatial maps.
    si = image / 3.0
    o = 200 - image / 2.0
    al = np.exp(-(((xx - 60) ** 2 + (yy - 25) ** 2) / 120.0)) * 20
    ca = np.clip(image - 140, 0, None) / 4.0
    cube = np.stack([ca, o, al, si], axis=2) + rng.poisson(0.5, size=(96, 96, 4)).astype(float)
    mask3 = rng.random(cube.shape) < 0.35
    rec3 = BPFAEM(K=96, patch_size=6, batch_size=512, n_epochs=2, seed=0).fit_reconstruct(
        cube, mask3
    ).reconstruction
    print(f"cube:  masked PSNR={psnr(cube, np.where(mask3, cube, 0)):.2f} dB -> "
          f"BPFA-EM PSNR={psnr(cube, rec3):.2f} dB")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "demo_image_reconstruction.npy", rec)
    np.save(out / "demo_cube_reconstruction.npy", rec3)
    print(f"saved reconstructions to {out}")


if __name__ == "__main__":
    main()
