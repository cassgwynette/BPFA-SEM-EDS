"""
bpfa.py
-------
Top-level BPFA reconstruction function.

MATLAB original: BPFA.m
  by Etienne Monier / Zhengming Xing
"""

import time

import numpy as np

from .cov_matrix import cov_matrix
from .vectorize_patch import vectorize_patch
from .bpfa_gp import bpfa_gp
from .inpainting_output import inpainting_output


def bpfa(
    Y: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    *,
    n_iter: int = 100,
    K: int = 128,
    step: int = 1,
    omega: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Beta Process Factor Analysis reconstruction of a (hyper)spectral image.

    Parameters
    ----------
    Y:
        Input image, shape ``(n1, n2)`` (single band) or
        ``(n1, n2, n_band)`` (multi-band / hyperspectral).
        Must be a floating-point array.
    mask:
        2-D boolean observation mask, shape ``(n1, n2)``.
        ``True`` → pixel was sampled.
    patch_size:
        Spatial side length of each square patch.  Typical values are 2 or 4.
        For hyperspectral data the patch vector has length
        ``patch_size**2 * n_band``.
    n_iter:
        Number of Gibbs sampling iterations (default 100).
    K:
        Dictionary size — number of atoms (default 128).
    step:
        Stride between consecutive patch origins (default 1 = fully
        overlapping).  Increase to reduce computation at the cost of
        reconstruction quality.
    omega:
        GP kernel length-scale.  For the spectral prior, set this close to
        the wavelength spacing (default 1.0 for unit-spaced band indices).
    rng:
        Optional NumPy random generator for reproducibility.

    Returns
    -------
    np.ndarray
        Reconstructed image, same shape as ``Y``.

    Examples
    --------
    >>> import numpy as np
    >>> from bpfa import bpfa
    >>> Y = np.random.rand(64, 64, 10)
    >>> mask = np.random.rand(64, 64) > 0.5
    >>> Yhat = bpfa(Y, mask, patch_size=4, n_iter=50, K=64)

    Notes
    -----
    For large images, consider increasing ``step`` or reducing ``patch_size``
    to keep runtime manageable.
    """
    Y = np.asarray(Y, dtype=float)
    squeeze = Y.ndim == 2
    if Y.ndim == 2:
        Y = Y[:, :, np.newaxis]  # treat as single-band cube

    mask = np.asarray(mask, dtype=bool)
    n1, n2, n_band = Y.shape

    t_start = time.perf_counter()

    # 1. Vectorise patches
    print("Vectorising patches ...")
    X, Index, Itab, Jtab = vectorize_patch(Y, mask, patch_size, step)

    # 2. Build GP covariance (unit-spaced band indices → identity-like kernel)
    band_indices = np.arange(1, n_band + 1, dtype=float)
    miss_index = np.zeros(n_band * patch_size ** 2, dtype=bool)  # no missing bands here
    R, _Ron, _Rn = cov_matrix(band_indices, omega, patch_size, miss_index)

    # 3. Gibbs sampler
    print("Running BPFA Gibbs sampler ...")
    A, S, Z, tao = bpfa_gp(X, Index, R, K, patch_size, n_iter, rng=rng)

    # 4. Reconstruct patches then fold back into the image
    print("Reconstructing image ...")
    im_hat = A @ (Z * S).T                        # (P, N_patches)
    Xhat = inpainting_output(im_hat, patch_size, n1, n2, Itab, Jtab)

    elapsed = time.perf_counter() - t_start
    h = int(elapsed // 3600)
    m = int((elapsed % 3600) // 60)
    s = elapsed % 60
    if h:
        print(f"Elapsed time: {h:2d}h {m:2d}m {s:4.1f}s")
    elif m:
        print(f"Elapsed time: {m:2d}m {s:4.1f}s")
    else:
        print(f"Elapsed time: {s:4.1f}s")

    # Drop the singleton band axis if input was 2-D
    if squeeze:
        return Xhat[:, :, 0]
    return Xhat
