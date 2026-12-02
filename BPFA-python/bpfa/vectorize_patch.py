"""
vectorize_patch.py
------------------
Sample and vectorize patches from a hyperspectral image.

MATLAB original: VectorizePatch.m
  by Etienne Monier / Zhengming Xing
"""

import numpy as np
import scipy.sparse as sp


def vectorize_patch(
    XX: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    step: int = 1,
) -> tuple[np.ndarray, sp.csc_matrix, np.ndarray, np.ndarray]:
    """Extract overlapping patches from an image and return them as columns.

    For each spatial location ``(i, j)`` on the patch grid, a
    ``patch_size × patch_size × n_band`` sub-cube is extracted from ``XX``
    and vectorised in ``(band, col, row)`` order (matching the MATLAB
    ``permute([3,2,1])`` convention).  The corresponding binary observation
    mask is treated the same way.

    Parameters
    ----------
    XX:
        Input image of shape ``(n1, n2)`` or ``(n1, n2, n3)``.
        A 2-D image is treated as a single-band cube.
    mask:
        2-D boolean array of shape ``(n1, n2)``.  ``True`` → pixel observed.
    patch_size:
        Spatial side length of each square patch.
    step:
        Stride between consecutive patch origins (in pixels).  Larger values
        reduce overlap and lower memory/compute cost.

    Returns
    -------
    X:
        Dense data matrix of shape ``(patch_size**2 * n3, N_patches)``.
    Index:
        Sparse boolean indicator matrix, same shape as ``X``, stored as
        ``scipy.sparse.csc_matrix``.
    Itab:
        Row indices of patch top-left corners (0-based), length ``Ni``.
    Jtab:
        Column indices of patch top-left corners (0-based), length ``Nj``.

    Notes
    -----
    MATLAB uses 1-based indexing; all indices here are 0-based.
    """
    XX = np.asarray(XX, dtype=float)
    if XX.ndim == 2:
        XX = XX[:, :, np.newaxis]

    n1, n2, n3 = XX.shape
    mask = np.asarray(mask, dtype=bool)

    # Build 3-D mask by broadcasting over bands
    mask3 = np.broadcast_to(mask[:, :, np.newaxis], (n1, n2, n3))

    # Patch origin grids (0-based, inclusive of the last valid position)
    i_range = np.arange(0, n1 - patch_size + 1, step)
    if len(i_range) == 0 or i_range[-1] != n1 - patch_size:
        i_range = np.append(i_range, n1 - patch_size)

    j_range = np.arange(0, n2 - patch_size + 1, step)
    if len(j_range) == 0 or j_range[-1] != n2 - patch_size:
        j_range = np.append(j_range, n2 - patch_size)

    Ni = len(i_range)
    Nj = len(j_range)
    n_patches = Ni * Nj
    patch_len = patch_size ** 2 * n3

    X = np.zeros((patch_len, n_patches), dtype=float)
    Index = np.zeros((patch_len, n_patches), dtype=bool)

    col = 0
    for j in j_range:
        for i in i_range:
            # Extract the spatial patch; shape (patch_size, patch_size, n3)
            patch = XX[i : i + patch_size, j : j + patch_size, :]
            pmask = mask3[i : i + patch_size, j : j + patch_size, :]

            # MATLAB permute([3,2,1]) → axes (band, spatial-col, spatial-row)
            # then flatten in C order to get a column vector
            X[:, col] = patch.transpose(2, 1, 0).ravel()
            Index[:, col] = pmask.transpose(2, 1, 0).ravel()
            col += 1

    return X, sp.csc_matrix(Index), i_range, j_range
