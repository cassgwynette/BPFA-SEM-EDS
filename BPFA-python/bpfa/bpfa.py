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
from .inpainting_output import inpainting_output, inpainting_output_from_patches


def bpfa(
    Y: np.ndarray,
    mask: np.ndarray | None,
    patch_size: int,
    *,
    n_iter: int = 100,
    K: int = 128,
    step: int = 1,
    omega: float = 1.0,
    rng: np.random.Generator | None = None,
    return_losses: bool = False,
    low_memory: bool = True,
    learn_dictionary: bool = True,
    dictionary_A: np.ndarray | None = None,
    return_dictionary: bool = False,
):
    """Beta Process Factor Analysis reconstruction of a (hyper)spectral image.

    Parameters
    ----------
    Y:
        Input image, shape ``(n1, n2)`` (single band) or
        ``(n1, n2, n_band)`` (multi-band / hyperspectral).
        May be ``float32`` or ``float64``; the output uses the same floating
        dtype.  Non-floating input is reconstructed as ``float32`` by the
        low-memory path and ``float64`` by the dense reference path.
    mask:
        Boolean observation mask.  Use shape ``(n1, n2)`` for the same spatial
        sample pattern across all bands, or shape ``(n1, n2, n_band)`` for a
        per-band 3D sample mask.  ``True`` → entry was sampled.  If ``None``,
        the mask is inferred from ``Y`` as finite, non-zero entries
        (``np.isfinite(Y) & (Y != 0)``), suitable for data that is already
        sparsely sampled.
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
    return_losses:
        If ``True``, also return the observed-entry reconstruction MSE per
        iteration.
    low_memory:
        If ``True`` (default), build the patch matrix and run the Gibbs
        sampler on the sparse observation support, and fold the
        reconstruction in blocks.  This is mathematically equivalent to the
        dense implementation but avoids allocating ``(P, N_patches)`` arrays;
        it is strongly recommended for sparsely sampled data.  Set to
        ``False`` to use the original dense implementation (useful for small
        reference runs and equivalence tests).
    learn_dictionary:
        If ``True`` (default), learn the dictionary ``A`` with Gibbs updates.
        If ``False``, keep ``A`` fixed to ``dictionary_A`` and only infer the
        coefficients/indicators/noise (useful for transferring a dictionary).
    dictionary_A:
        Optional initial/fixed dictionary of shape ``(P, K)``.
    return_dictionary:
        If ``True``, also return the learned/fixed dictionary ``A``.

    Returns
    -------
    np.ndarray or tuple
        Reconstructed image, same shape as ``Y``. If ``return_losses`` and/or
        ``return_dictionary`` are requested, extra values are appended in the
        order ``(Xhat, losses, A)`` (only those requested are included).
    """
    Y = np.asarray(Y)

    squeeze = Y.ndim == 2
    if Y.ndim == 2:
        Y = Y[:, :, np.newaxis]  # treat as single-band cube

    n1, n2, n_band = Y.shape
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim not in (2, 3):
            raise ValueError(f"mask must be 2D or 3D, got ndim={mask.ndim}.")
        if mask.shape[:2] != (n1, n2):
            raise ValueError(
                f"mask spatial shape must be {(n1, n2)}, got {mask.shape[:2]}."
            )
        if mask.ndim == 3 and mask.shape != (n1, n2, n_band):
            raise ValueError(
                f"3D mask must have shape {(n1, n2, n_band)}, got {mask.shape}."
            )

    # Preserve float32 inputs so large datacubes are not silently expanded to
    # float64.  For a non-floating (e.g. integer EDS counts) cube the
    # low-memory path can read the compact input in place and reconstruct in
    # single precision, avoiding a full-cube float64 upcast entirely.  The
    # dense reference path keeps the historical float64 conversion.
    if np.issubdtype(Y.dtype, np.floating):
        out_dtype = Y.dtype if Y.dtype in (np.float32, np.float64) else np.float64
    elif low_memory:
        out_dtype = np.float32
    else:
        Y = Y.astype(float)
        out_dtype = np.float64

    t_start = time.perf_counter()

    # 1. Vectorise patches.  The low-memory path only stores observed entries.
    print("Vectorising patches ...")
    X, Index, Itab, Jtab = vectorize_patch(
        Y, mask, patch_size, step, sparse=low_memory
    )

    P = patch_size ** 2 * n_band
    n_patches = len(Itab) * len(Jtab)
    use_sparse = low_memory
    if use_sparse and Index.nnz > 0.35 * P * n_patches:
        # For nearly fully-observed problems the sparse representation is not
        # beneficial; fall back to the dense reference implementation.
        X = X.toarray()
        use_sparse = False

    # The dense cube is no longer needed once the patch matrix exists.
    del Y

    # 2. Build GP covariance (unit-spaced band indices → identity-like kernel)
    band_indices = np.arange(1, n_band + 1, dtype=float)
    miss_index = np.zeros(n_band * patch_size ** 2, dtype=bool)  # no missing bands here
    R, _Ron, _Rn = cov_matrix(band_indices, omega, patch_size, miss_index)

    # 3. Gibbs sampler
    print("Running BPFA Gibbs sampler ...")
    method = "sparse" if use_sparse else "dense"
    fixed_A = None
    if not learn_dictionary:
        if dictionary_A is None:
            raise ValueError("dictionary_A is required when learn_dictionary=False.")
        fixed_A = np.asarray(dictionary_A, dtype=float)
        if fixed_A.shape[0] != P:
            raise ValueError(
                f"dictionary_A must have shape (P, K)=({P}, K), got {fixed_A.shape}."
            )
        if fixed_A.shape[1] != K:
            K = fixed_A.shape[1]
        if fixed_A.shape != (P, K):
            raise ValueError(
                f"dictionary_A must have shape {(P, K)} (P=patch_size**2*n_band, K), "
                f"got {fixed_A.shape}."
            )

    A, S, Z, tao, losses = bpfa_gp(
        X,
        Index,
        R,
        K,
        patch_size,
        n_iter,
        rng=rng,
        method=method,
        fixed_A=fixed_A,
    )

    # 4. Reconstruct patches then fold back into the image
    print("Reconstructing image ...")
    del X, Index

    if use_sparse:
        Xhat = inpainting_output_from_patches(
            A,
            S,
            Z,
            patch_size,
            n1,
            n2,
            Itab,
            Jtab,
            dtype=out_dtype,
        )
    else:
        im_hat = A @ (Z * S).T
        Xhat = inpainting_output(im_hat, patch_size, n1, n2, Itab, Jtab)
        if Xhat.dtype != out_dtype:
            Xhat = Xhat.astype(out_dtype)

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
        Xhat = Xhat[:, :, 0]

    result = [Xhat]
    if return_losses:
        result.append(losses)
    if return_dictionary:
        result.append(A)
    if len(result) == 1:
        return result[0]
    return tuple(result)
