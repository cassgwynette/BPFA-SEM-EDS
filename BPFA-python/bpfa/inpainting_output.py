"""
inpainting_output.py
--------------------
Reconstruct the full hyperspectral image from overlapping patch columns.

MATLAB original: InpaintingOutput.m
  by Etienne Monier / Zhengming Xing
"""

import numpy as np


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
    The vector layout follows the MATLAB ``permute([3,2,1])`` convention used
    in ``VectorizePatch``: the patch is shaped as
    ``(n3, patch_size, patch_size)`` before transposing back to
    ``(patch_size, patch_size, n3)``.
    """
    n1_patch = image.shape[0]
    n3 = n1_patch // (patch_size * patch_size)

    rec_image = np.zeros((m, n, n3), dtype=float)
    overlap_count = np.zeros((m, n, n3), dtype=float)

    col = 0
    for j in Jtab:
        for i in Itab:
            # Reshape from flat vector → (n3, patch_size, patch_size)
            # then transpose back to (patch_size, patch_size, n3)
            patch = image[:, col].reshape(n3, patch_size, patch_size).transpose(2, 1, 0)

            rec_image[i : i + patch_size, j : j + patch_size, :] += patch
            overlap_count[i : i + patch_size, j : j + patch_size, :] += 1.0
            col += 1

    # Avoid division by zero (should not occur for a valid Itab/Jtab)
    overlap_count[overlap_count == 0] = 1.0
    rec_image /= overlap_count

    return rec_image
