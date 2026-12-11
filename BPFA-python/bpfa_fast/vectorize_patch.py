"""
vectorize_patch.py
------------------
Sample and vectorize patches from a hyperspectral image.

MATLAB original: VectorizePatch.m
  by Etienne Monier / Zhengming Xing
"""

import numpy as np
import scipy.sparse as sp


def _patch_origins(n: int, patch_size: int, step: int) -> np.ndarray:
    """Return the 0-based patch origins along one spatial axis."""
    origins = np.arange(0, n - patch_size + 1, step)
    if len(origins) == 0 or origins[-1] != n - patch_size:
        origins = np.append(origins, n - patch_size)
    return origins


def vectorize_patch(
    XX: np.ndarray,
    mask: np.ndarray | None,
    patch_size: int,
    step: int = 1,
    *,
    sparse: bool = False,
) -> tuple[np.ndarray | sp.spmatrix, sp.csc_matrix, np.ndarray, np.ndarray]:
    """Extract overlapping patches from an image and return them as columns.

    For each spatial location ``(i, j)`` on the patch grid, a
    ``patch_size × patch_size × n_band`` sub-cube is extracted from ``XX``
    and vectorised in ``(col, row, band)`` order: the entry for spatial
    offset ``s = dj * patch_size + di`` (``di`` row offset, ``dj`` column
    offset) and band ``b`` sits at index ``s * n_band + b``.  This
    spatial-major, band-fastest layout matches the block-diagonal GP
    covariance built by :func:`bpfa_fast.cov_matrix.cov_matrix` (one
    contiguous band block per spatial position, as in the MATLAB
    ``permute([3,2,1])`` + column-major flatten).  The corresponding
    binary observation mask is treated the same way.

    Parameters
    ----------
    XX:
        Input image of shape ``(n1, n2)`` or ``(n1, n2, n3)``.
        A 2-D image is treated as a single-band cube.
    mask:
        Boolean observation mask.  Either shape ``(n1, n2)`` (same spatial
        mask for all bands) or shape ``(n1, n2, n3)`` (per-band 3D mask).
        ``True`` → entry observed.  If ``None``, every finite entry is
        observed (``np.isfinite(XX)``) — zero entries count as measured.
        To observe only (e.g.) non-zero entries of already-sparse data,
        pass that mask explicitly.
    patch_size:
        Spatial side length of each square patch.
    step:
        Stride between consecutive patch origins (in pixels).  Larger values
        reduce overlap and lower memory/compute cost.
    sparse:
        If ``True``, return ``X`` and ``Index`` as ``scipy.sparse`` matrices
        containing only the observed (masked-in) entries.  This avoids the
        dense ``(patch_size**2 * n3, N_patches)`` allocation and is the
        memory-efficient path used by :func:`bpfa.bpfa`.  The default
        (``False``) preserves the original dense return type.

    Returns
    -------
    X:
        Dense data matrix of shape ``(patch_size**2 * n3, N_patches)`` when
        ``sparse=False``; a ``scipy.sparse`` matrix with the same shape and
        values only at observed entries when ``sparse=True``.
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
    XX = np.asarray(XX)
    if XX.ndim == 2:
        XX = XX[:, :, np.newaxis]

    n1, n2, n3 = XX.shape
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)

        if mask.ndim == 2:
            if mask.shape != (n1, n2):
                raise ValueError(
                    f"2D mask must have shape {(n1, n2)}, got {mask.shape}."
                )
        elif mask.ndim == 3:
            if mask.shape != (n1, n2, n3):
                raise ValueError(
                    f"3D mask must have shape {(n1, n2, n3)}, got {mask.shape}."
                )
        else:
            raise ValueError(
                f"mask must be 2D or 3D, got ndim={mask.ndim}."
            )

    # Patch origin grids (0-based, inclusive of the last valid position)
    i_range = _patch_origins(n1, patch_size, step)
    j_range = _patch_origins(n2, patch_size, step)

    Ni = len(i_range)
    Nj = len(j_range)
    n_patches = Ni * Nj
    patch_len = patch_size ** 2 * n3

    if not sparse:
        # ------------------------------------------------------------------
        # Original dense path (unchanged behaviour, kept as the reference
        # implementation for small problems and equivalence tests).
        # ------------------------------------------------------------------
        if mask is None:
            mask3 = np.isfinite(XX)
        elif mask.ndim == 2:
            mask3 = np.broadcast_to(mask[:, :, np.newaxis], (n1, n2, n3))
        else:
            mask3 = mask

        X = np.zeros((patch_len, n_patches), dtype=float)
        Index = np.zeros((patch_len, n_patches), dtype=bool)

        col = 0
        for j in j_range:
            for i in i_range:
                # Extract the spatial patch; shape (patch_size, patch_size, n3)
                patch = XX[i : i + patch_size, j : j + patch_size, :]
                pmask = mask3[i : i + patch_size, j : j + patch_size, :]

                # Axes (spatial-col, spatial-row, band): band varies fastest,
                # matching cov_matrix's per-spatial-position band blocks.
                X[:, col] = patch.transpose(1, 0, 2).ravel()
                Index[:, col] = pmask.transpose(1, 0, 2).ravel()
                col += 1

        return X, sp.csc_matrix(Index), i_range, j_range

    # ----------------------------------------------------------------------
    # Sparse (low-memory) path: only materialise entries selected by the
    # observation mask.  The result is mathematically the same as
    # ``X_dense * Index_dense`` where the Gibbs sampler is concerned.
    # ----------------------------------------------------------------------
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    col = 0
    for j in j_range:
        for i in i_range:
            patch = XX[i : i + patch_size, j : j + patch_size, :]

            if mask is None:
                pmask = np.isfinite(patch)
            elif mask.ndim == 2:
                pm = mask[i : i + patch_size, j : j + patch_size]
                pmask = np.broadcast_to(pm[:, :, np.newaxis], patch.shape)
            else:
                pmask = mask[i : i + patch_size, j : j + patch_size, :]

            # Flat index in (col, row, band) order.
            pidx = np.flatnonzero(pmask.transpose(1, 0, 2).reshape(-1))
            if pidx.size:
                cc, rr, band = np.unravel_index(
                    pidx, (patch_size, patch_size, n3)
                )
                rows.append(pidx)
                cols.append(np.full(pidx.size, col, dtype=np.int64))
                vals.append(np.asarray(patch[rr, cc, band]))
            col += 1

    shape = (patch_len, n_patches)
    if rows:
        row_arr = np.concatenate(rows)
        col_arr = np.concatenate(cols)
        val_arr = np.concatenate(vals)
    else:
        row_arr = np.empty(0, dtype=np.int64)
        col_arr = np.empty(0, dtype=np.int64)
        val_arr = np.empty(0, dtype=XX.dtype)

    Index = sp.coo_matrix(
        (np.ones(row_arr.size, dtype=bool), (row_arr, col_arr)),
        shape=shape,
    ).tocsc()
    X = sp.coo_matrix((val_arr, (row_arr, col_arr)), shape=shape).tocsc()

    return X, Index, i_range, j_range
