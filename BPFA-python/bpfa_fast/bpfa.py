"""Top-level BPFA reconstruction using the fast sampler.

This mirrors :func:`bpfa.bpfa` (same arguments and output conventions) but
delegates the Gibbs sweep to :mod:`bpfa_fast.bpfa_gp`, which uses:

* a bounded BLAS/LAPACK thread pool (``blas_threads``, default 1),
* one Cholesky factorisation per atom instead of ``inv`` + ``chol``, and
* float32 working arrays (``dtype``, default ``np.float32``).

The patch vectorisation, GP covariance and image folding routines are
vendored copies (from ``BPFA-dep/bpfa``) so this package is self-contained.
"""

from __future__ import annotations

import time

import numpy as np

from .cov_matrix import cov_matrix
from .inpainting_output import (
    inpainting_output,
    inpainting_output_from_patches,
)
from .vectorize_patch import vectorize_patch

from .bpfa_gp import bpfa_gp


def bpfa(
    Y: np.ndarray,
    mask: np.ndarray | None,
    patch_size: int,
    *,
    n_iter: int = 100,
    K: int = 128,
    step: int = 1,
    omega: float = 1.0,
    wavelengths: np.ndarray | None = None,
    use_gp: bool = False,
    rng: np.random.Generator | None = None,
    return_losses: bool = False,
    low_memory: bool = True,
    learn_dictionary: bool = True,
    dictionary_A: np.ndarray | None = None,
    return_dictionary: bool = False,
    dtype: np.dtype | type = np.float32,
    blas_threads: int | None = 1,
    verbose: bool = False,
    device: str = "cpu",
    collect_from: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Beta Process Factor Analysis reconstruction (fast implementation).

    Parameters mirror :func:`bpfa.bpfa`.  The additional ``dtype`` and
    ``blas_threads`` arguments control the sampler's working precision and the
    BLAS thread limit; ``device="gpu"`` selects the Intel XPU sampler
    (sparse, float32 only); ``collect_from`` (1-based iteration) selects a
    posterior-mean reconstruction averaged over Gibbs samples from that
    iteration on, instead of the final single sample.  See
    :func:`bpfa_fast.bpfa_gp`.  ``use_gp=False`` (the default) selects the
    non-GP BPFA variant (Xing et al. eq. 5: atoms i.i.d. ``N(0, P^{-1} I)``;
    ``omega`` is then ignored).  ``wavelengths`` optionally gives the band
    coordinates for the GP kernel (eq. 11 uses ``|lambda_j - lambda_j'|``;
    ``omega`` is in the same units); by default unit-spaced band indices
    ``1..n_band`` are used.
    """
    Y = np.asarray(Y)
    if Y.ndim not in (2, 3):
        raise ValueError(f"Y must be 2D (image) or 3D (cube), got shape {Y.shape}.")

    squeeze = Y.ndim == 2
    if Y.ndim == 2:
        Y = Y[:, :, np.newaxis]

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
    if wavelengths is not None:
        wavelengths = np.asarray(wavelengths, dtype=float)
        if wavelengths.shape != (n_band,) or not np.all(np.isfinite(wavelengths)):
            raise ValueError(
                f"wavelengths must be finite with shape ({n_band},), "
                f"got shape {wavelengths.shape}."
            )

    # Preserve the output dtype convention of the reference implementation.
    if np.issubdtype(Y.dtype, np.floating):
        out_dtype = (
            Y.dtype if Y.dtype in (np.float32, np.float64) else np.float64
        )
    elif low_memory:
        out_dtype = np.float32
    else:
        Y = Y.astype(float)
        out_dtype = np.float64

    t_start = time.perf_counter()

    if verbose:
        print("Vectorising patches ...")
    X, Index, Itab, Jtab = vectorize_patch(
        Y, mask, patch_size, step, sparse=low_memory
    )

    P = patch_size ** 2 * n_band
    n_patches = len(Itab) * len(Jtab)
    use_sparse = low_memory
    if use_sparse and device != "gpu" and Index.nnz > 0.35 * P * n_patches:
        X = X.toarray()
        use_sparse = False

    del Y

    if use_gp:
        band_indices = (
            wavelengths if wavelengths is not None
            else np.arange(1, n_band + 1, dtype=float)
        )
        miss_index = np.zeros(n_band * patch_size ** 2, dtype=bool)
        R, _Ron, _Rn = cov_matrix(band_indices, omega, patch_size, miss_index)
    else:
        R = None  # non-GP BPFA: identity prior handled inside the sampler

    if verbose:
        print("Running BPFA Gibbs sampler ...")
    # The GPU backend implements the sparse sampler only.
    method = "sparse" if (use_sparse or device == "gpu") else "dense"
    fixed_A = None
    if not learn_dictionary:
        if dictionary_A is None:
            raise ValueError("dictionary_A is required when learn_dictionary=False.")
        fixed_A = np.asarray(dictionary_A, dtype=float)
        if fixed_A.ndim != 2 or fixed_A.shape[0] != P:
            raise ValueError(
                f"dictionary_A must have shape (P, K)=({P}, K), got {fixed_A.shape}."
            )
        if fixed_A.shape[1] != K:
            K = fixed_A.shape[1]
    gp_result = bpfa_gp(
        X,
        Index,
        R,
        K,
        patch_size,
        n_iter,
        rng=rng,
        method=method,
        dtype=dtype,
        blas_threads=blas_threads,
        verbose=verbose,
        fixed_A=fixed_A,
        device=device,
        collect_from=collect_from,
        use_gp=use_gp,
    )
    if collect_from is None:
        A, S, Z, tao, losses = gp_result
        patch_mean = None
    else:
        A, S, Z, tao, losses, patch_mean = gp_result

    if verbose:
        print("Reconstructing image ...")
    del X, Index

    if patch_mean is not None:
        Xhat = inpainting_output(patch_mean, patch_size, n1, n2, Itab, Jtab)
        del patch_mean
        if Xhat.dtype != out_dtype:
            Xhat = Xhat.astype(out_dtype)
    elif use_sparse:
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

    if verbose:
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
