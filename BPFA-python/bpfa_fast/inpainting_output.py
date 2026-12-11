"""
inpainting_output.py
--------------------
Reconstruct the full hyperspectral image from overlapping patch columns.

MATLAB original: InpaintingOutput.m
  by Etienne Monier / Zhengming Xing
"""

import numpy as np


def _overlap_and_fold(
    image_columns,
    patch_size: int,
    m: int,
    n: int,
    Itab: np.ndarray,
    Jtab: np.ndarray,
    rec_image: np.ndarray,
    overlap_count: np.ndarray,
    start_col: int = 0,
    end_col: int | None = None,
) -> None:
    """Fold a range of patch columns into preallocated accumulators."""
    n1_patch = rec_image.shape[2] * patch_size * patch_size
    n3 = n1_patch // (patch_size * patch_size)
    Ni = len(Itab)

    if end_col is None:
        end_col = image_columns.shape[1]

    for local_col in range(end_col - start_col):
        col = start_col + local_col
        jj, ii = divmod(col, Ni)
        i = int(Itab[ii])
        j = int(Jtab[jj])

        patch = (
            image_columns[:, local_col]
            .reshape(patch_size, patch_size, n3)
            .transpose(1, 0, 2)
        )

        rec_image[i : i + patch_size, j : j + patch_size, :] += patch
        overlap_count[i : i + patch_size, j : j + patch_size] += 1.0


def inpainting_output(
    image: np.ndarray,
    patch_size: int,
    m: int,
    n: int,
    Itab: np.ndarray,
    Jtab: np.ndarray,
) -> np.ndarray:
    """Average overlapping patch estimates back into an image.

    Each column of ``image`` contains a vectorised patch whose spatial origin
    is given by the corresponding entries of ``Itab`` and ``Jtab``.  Patches
    are accumulated and then divided by the overlap count to give the final
    estimate.

    Parameters
    ----------
    image:
        Reconstructed patch matrix of shape
        ``(patch_size**2 * n3, N_patches)``.
    patch_size:
        Spatial side length of each square patch.
    m:
        Height (rows) of the output image.
    n:
        Width (columns) of the output image.
    Itab:
        Row indices of patch top-left corners (0-based).
    Jtab:
        Column indices of patch top-left corners (0-based).

    Returns
    -------
    np.ndarray
        Reconstructed image of shape ``(m, n, n3)``.

    Notes
    -----
    The vector layout is the spatial-major, band-fastest order used by
    ``vectorize_patch`` (entry ``s * n3 + b`` for spatial offset ``s`` and
    band ``b``, matching ``cov_matrix``): the patch is reshaped to
    ``(patch_size, patch_size, n3)`` in ``(col, row, band)`` order before
    transposing back to ``(patch_size, patch_size, n3)`` in
    ``(row, col, band)`` order.

    The overlap count is the same for every spectral channel, so it is stored
    as a 2-D ``(m, n)`` array and broadcast over the band axis.  This is
    numerically identical to the original full-cube count but uses far less
    memory.
    """
    n1_patch = image.shape[0]
    n3 = n1_patch // (patch_size * patch_size)

    rec_image = np.zeros((m, n, n3), dtype=float)
    overlap_count = np.zeros((m, n), dtype=float)

    _overlap_and_fold(
        image, patch_size, m, n, Itab, Jtab, rec_image, overlap_count
    )

    # Avoid division by zero (should not occur for a valid Itab/Jtab)
    overlap_count[overlap_count == 0] = 1.0
    rec_image /= overlap_count[:, :, None]

    return rec_image


def inpainting_output_from_patches(
    A: np.ndarray,
    S: np.ndarray,
    Z: np.ndarray,
    patch_size: int,
    m: int,
    n: int,
    Itab: np.ndarray,
    Jtab: np.ndarray,
    *,
    chunk: int = 8192,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Fold ``A @ (Z * S).T`` into an image without materialising it all.

    This is the memory-efficient equivalent of::

        im_hat = A @ (Z * S).T
        rec = inpainting_output(im_hat, patch_size, m, n, Itab, Jtab)

    The patch matrix is generated ``chunk`` columns at a time and accumulated
    directly into the output image.  Results are identical to the dense path
    (the columns are visited in the same order), but peak memory is
    ``O(P * chunk + m * n * n3)`` instead of ``O(P * N_patches)``.
    """
    n3 = A.shape[0] // (patch_size * patch_size)
    Ni = len(Itab)
    Nj = len(Jtab)
    N = Ni * Nj

    rec_image = np.zeros((m, n, n3), dtype=dtype)
    overlap_count = np.zeros((m, n), dtype=np.float64)

    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        block = A @ (Z[start:end] * S[start:end]).T
        _overlap_and_fold(
            block,
            patch_size,
            m,
            n,
            Itab,
            Jtab,
            rec_image,
            overlap_count,
            start_col=start,
            end_col=end,
        )

    overlap_count[overlap_count == 0] = 1.0
    rec_image /= overlap_count[:, :, None].astype(dtype, copy=False)

    return rec_image
