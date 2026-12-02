"""
missing_band.py
---------------
Withhold a subset of spectral bands to simulate missing-band reconstruction.

MATLAB original: MissingBand.m
  by Zhengming Xing, Duke University
"""

import numpy as np


def missing_band(
    band_ratio: float,
    n_band: int,
    patch_size: int,
    X: np.ndarray,
    Index: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly designate bands as observed / missing and subset the data.

    A random permutation of the ``n_band`` spectral bands is drawn and the
    first ``ceil(band_ratio * n_band)`` bands are kept as *observed*.  The
    data and indicator matrices are then row-subset to the observed bands
    (each band corresponds to one row per pixel inside the patch, hence the
    row mask is tiled ``patch_size**2`` times, matching the MATLAB
    ``repmat(tempbandindex, PatchSize^2, 1)``).

    Parameters
    ----------
    band_ratio:
        Fraction of bands that remain *observed*, in ``[0, 1]``.
    n_band:
        Total number of spectral bands.
    patch_size:
        Spatial patch side length (data rows are grouped in
        ``patch_size**2`` pixel blocks).
    X:
        Data matrix of shape ``(n_band * patch_size**2, N)``.
    Index:
        Indicator matrix, same shape as ``X`` (dense or sparse).
    rng:
        Optional NumPy random generator (for reproducibility).

    Returns
    -------
    X_obs:
        Row-subset of ``X`` containing only observed bands.
    Index_obs:
        Row-subset of ``Index`` with the same rows.
    MissIndex:
        Boolean array of length ``n_band * patch_size**2``; ``True`` marks
        rows belonging to missing bands.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_keep = int(np.ceil(band_ratio * n_band))
    n_keep = max(0, min(n_keep, n_band))

    perm = rng.permutation(n_band)
    band_mask = np.zeros(n_band, dtype=bool)
    band_mask[perm[:n_keep]] = True  # observed bands

    # Row-level band mask: (patch_size**2) consecutive pixel blocks of n_band
    # rows each; row r corresponds to band r % n_band.
    row_mask = np.tile(band_mask, patch_size ** 2)  # True = observed
    miss_index = ~row_mask

    X_obs = X[row_mask, :]
    if hasattr(Index, "tocsr") or hasattr(Index, "shape"):
        try:
            Index_obs = Index[row_mask, :]
        except TypeError:
            Index_obs = np.asarray(Index, dtype=bool)[row_mask, :]
    else:
        Index_obs = np.asarray(Index, dtype=bool)[row_mask, :]

    return X_obs, Index_obs, miss_index
