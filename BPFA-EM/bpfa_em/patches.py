"""Patch (subregion) extraction and reassembly for BPFA-EM.

Implements the "batch generation / signal unwrapping" and
"reconstruction / signal wrapping" steps of Wells thesis §3.2.1 and
§3.2.5, in a *partial unwrap* form: patches for a mini-batch are
gathered on the fly from their origins instead of materialising the
full unwrapped patch matrix for the whole dataset.

Data layout
-----------
A dataset is a 3-D array ``(H, W, C)`` (a 2-D image is ``C == 1``).
A patch is a ``(ph, pw, C)`` sub-cube; it always spans **all**
channels (joint spectral-spatial model).  Patch vectors flatten the
sub-cube in C order, i.e. patch index ``((di * pw) + dj) * C + c``
for row offset ``di``, column offset ``dj`` and channel ``c``.

Patch origins along an axis of length ``n`` are
``0, step, 2*step, ...`` with the last legal origin ``n - patch``
appended if the stride does not land on it (so edge pixels are
always covered).  Patch ``p = iy * Nj + ix`` has origin
``(origins_y[iy], origins_x[ix])`` (row-major patch index).
"""

from __future__ import annotations

import argparse
import operator
from dataclasses import dataclass

import numpy as np


def _as_int(value, name: str) -> int:
    """Return ``value`` as a plain int, rejecting bools and non-integers."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}.") from None


def _as_float64(value, name: str = "data") -> np.ndarray:
    """Return ``value`` as a float64 array, rejecting complex input.

    ``astype(np.float64)`` on complex data silently discards the
    imaginary part (with only a ``ComplexWarning``), which corrupts
    results instead of reporting the type error.  Other dtypes keep
    NumPy's usual conversion (ints/bools/numeric strings convert).
    """
    arr = np.asarray(value)
    if arr.dtype.kind == "c":
        raise TypeError(
            f"{name} must be real-valued, got complex dtype {arr.dtype}."
        )
    return arr.astype(np.float64, copy=False)


def patch_origins(n: int, patch_size: int, step: int) -> np.ndarray:
    """Return the 0-based patch origins along one spatial axis."""
    n = _as_int(n, "n")
    patch_size = _as_int(patch_size, "patch_size")
    step = _as_int(step, "step")
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1, got {patch_size}.")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    if step > patch_size:
        raise ValueError(
            f"step ({step}) must be <= patch_size ({patch_size}) so that "
            "every position is covered by at least one patch."
        )
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if patch_size > n:
        raise ValueError(
            f"patch_size ({patch_size}) exceeds axis length ({n})."
        )
    origins = np.arange(0, n - patch_size + 1, step)
    if len(origins) == 0 or origins[-1] != n - patch_size:
        origins = np.append(origins, n - patch_size)
    return origins


def _as_patch_size(patch_size) -> tuple[int, int]:
    """Normalise ``patch_size`` (int or ``(ph, pw)``) to ``(ph, pw)``."""
    if isinstance(patch_size, bool):
        raise TypeError("patch_size must be an int or a (ph, pw) tuple.")
    try:
        return (_as_int(patch_size, "patch_size"),) * 2
    except TypeError:
        pass
    try:
        ph, pw = patch_size
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "patch_size must be an int or a (ph, pw) tuple of two ints."
        ) from exc
    return (_as_int(ph, "patch_size[0]"), _as_int(pw, "patch_size[1]"))


@dataclass(frozen=True)
class PatchGrid:
    """Geometry of all overlapping patches of a dataset.

    Parameters
    ----------
    shape:
        Spatial shape ``(H, W)`` of the dataset.
    channels:
        Number of channels ``C`` (1 for a grayscale image).
    patch_size:
        ``(ph, pw)`` spatial patch shape, or a single int for square.
    step:
        Stride between patch origins; must be ``<= patch_size`` in
        each dimension so every pixel is covered by some patch.
    """

    shape: tuple[int, int]
    channels: int = 1
    patch_size: tuple[int, int] | int = 8
    step: int = 1

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2:
            raise ValueError(f"shape must be (H, W), got {shape!r}.")
        h = _as_int(shape[0], "shape[0]")
        w = _as_int(shape[1], "shape[1]")
        if h < 1 or w < 1:
            raise ValueError(f"shape entries must be >= 1, got {shape!r}.")
        channels = _as_int(self.channels, "channels")
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        ph, pw = _as_patch_size(self.patch_size)
        step = _as_int(self.step, "step")
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}.")
        if step > ph or step > pw:
            raise ValueError(
                f"step ({step}) must be <= patch_size ({ph}, {pw}) so "
                "that every pixel is covered by at least one patch."
            )
        object.__setattr__(self, "shape", (h, w))
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "patch_size", (ph, pw))
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "_origins_y", patch_origins(h, ph, step))
        object.__setattr__(self, "_origins_x", patch_origins(w, pw, step))

    @property
    def origins_y(self) -> np.ndarray:
        # A copy: PatchGrid is frozen, and handing out the internal
        # array would let callers corrupt the grid by mutating it.
        return self._origins_y.copy()

    @property
    def origins_x(self) -> np.ndarray:
        return self._origins_x.copy()

    @property
    def n_patches(self) -> int:
        return int(self._origins_y.size * self._origins_x.size)

    @property
    def patch_len(self) -> int:
        ph, pw = self.patch_size
        return int(ph * pw * self.channels)

    def all_origins(self) -> tuple[np.ndarray, np.ndarray]:
        """``(oy, ox)`` origin arrays for every patch, row-major order."""
        oy = np.repeat(self._origins_y, self._origins_x.size)
        ox = np.tile(self._origins_x, self._origins_y.size)
        return oy, ox


def unwrap_batch(
    data: np.ndarray,
    mask: np.ndarray,
    grid: PatchGrid,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather patches ``indices`` from ``data``/``mask`` (partial unwrap).

    Parameters
    ----------
    data:
        Dataset of shape ``(H, W, C)`` (2-D input is treated as C=1
        by the caller; see :func:`as_cube`).
    mask:
        Boolean observation mask of the same shape; ``True`` = observed.
    grid:
        Patch geometry matching ``data``.
    indices:
        Patch indices (row-major, see :class:`PatchGrid`).

    Returns
    -------
    X, M:
        Patch matrix ``(len(indices), patch_len)`` and its boolean
        observation mask.  Unobserved entries of ``X`` are 0.
    """
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError(f"indices must be 1-D, got shape {indices.shape}.")
    if indices.dtype.kind not in "iu":
        raise ValueError(
            f"indices must have an integer dtype, got {indices.dtype}."
        )
    if indices.size and (indices.min() < 0 or indices.max() >= grid.n_patches):
        raise ValueError(
            f"patch indices out of range [0, {grid.n_patches})."
        )
    data = _as_float64(data, "data")
    # Strict like as_mask(): a float mask must not be coerced via
    # astype(bool) (NaN would become True / observed).
    mask = _as_bool_mask(mask)
    if data.shape != (grid.shape[0], grid.shape[1], grid.channels):
        raise ValueError(
            f"data shape {data.shape} does not match grid "
            f"{(grid.shape[0], grid.shape[1], grid.channels)}."
        )
    if mask.shape != data.shape:
        raise ValueError(f"mask shape {mask.shape} != data shape {data.shape}.")

    oy_all, ox_all = grid.all_origins()
    oy = oy_all[indices]
    ox = ox_all[indices]
    ph, pw = grid.patch_size
    channels = grid.channels
    batch = indices.size
    X = np.zeros((batch, grid.patch_len), dtype=np.float64)
    M = np.zeros((batch, grid.patch_len), dtype=bool)
    for di in range(ph):
        for dj in range(pw):
            cols = slice(((di * pw) + dj) * channels, ((di * pw) + dj + 1) * channels)
            X[:, cols] = data[oy + di, ox + dj, :]
            M[:, cols] = mask[oy + di, ox + dj, :]
    X = np.where(M, X, 0.0)
    return X, M


def fold_patches(
    predictions: np.ndarray,
    oy: np.ndarray,
    ox: np.ndarray,
    grid: PatchGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Average patch predictions back into a dataset (signal wrapping).

    Parameters
    ----------
    predictions:
        ``(len(oy), patch_len)`` patch predictions.
    oy, ox:
        Origin of each prediction row.

    Returns
    -------
    recon, counts:
        ``recon`` of shape ``(H, W, C)`` (mean of covering patch
        predictions; 0 where no patch covers a voxel) and the
        per-voxel covering-patch ``counts`` of shape ``(H, W)``.
    """
    predictions = _as_float64(predictions, "predictions")
    oy = np.asarray(oy)
    ox = np.asarray(ox)
    if predictions.ndim != 2 or predictions.shape[1] != grid.patch_len:
        raise ValueError(
            f"predictions must have shape (B, {grid.patch_len}), "
            f"got {predictions.shape}."
        )
    if oy.shape != (predictions.shape[0],) or ox.shape != oy.shape:
        raise ValueError("oy/ox must be 1-D with one origin per prediction row.")
    if oy.dtype.kind not in "iu" or ox.dtype.kind not in "iu":
        raise ValueError(
            f"oy/ox must have integer dtypes, got {oy.dtype} / {ox.dtype}."
        )
    h, w = grid.shape
    channels = grid.channels
    ph, pw = grid.patch_size
    # Origins must place the whole patch inside the grid; otherwise
    # flat indices below silently wrap into other rows.
    if oy.size and (
        oy.min() < 0 or oy.max() > h - ph or ox.min() < 0 or ox.max() > w - pw
    ):
        raise ValueError(
            f"patch origins out of range for grid shape {(h, w)} with "
            f"patch_size {(ph, pw)}: need 0 <= oy <= {h - ph} and "
            f"0 <= ox <= {w - pw} (got oy in "
            f"[{int(oy.min())}, {int(oy.max())}], ox in "
            f"[{int(ox.min())}, {int(ox.max())}])."
        )
    acc = np.zeros((h * w, channels), dtype=np.float64)
    counts = np.zeros(h * w, dtype=np.int64)
    pred3 = predictions.reshape(-1, ph, pw, channels)
    for di in range(ph):
        for dj in range(pw):
            flat = (oy + di) * w + (ox + dj)
            np.add.at(acc, flat, pred3[:, di, dj, :])
            counts += np.bincount(flat, minlength=h * w)
    recon = np.zeros_like(acc)
    nz = counts > 0
    recon[nz] = acc[nz] / counts[nz, None]
    return recon.reshape(h, w, channels), counts.reshape(h, w)


def crop_box(crop, ny: int, nx: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Validate a crop spec and return ``((y0, y1), (x0, x1))`` for a ``(ny, nx)`` image.

    ``crop`` is ``None`` (whole image), an ``int`` square top-left
    size, or ``((y0, y1), (x0, x1))``.  Starts must be ``>= 0`` and
    stops must exceed starts; stops beyond the image are clipped to
    the image extent (so an oversized crop yields the whole image),
    while a start at/beyond the edge — an empty crop — is an error.
    Negative sizes/stops are errors, never silently reinterpreted
    as Python negative-index slices.  All loaders and CLI paths share
    this validation so a crop means the same thing everywhere.
    """
    ny = _as_int(ny, "ny")
    nx = _as_int(nx, "nx")
    if ny < 1 or nx < 1:
        raise ValueError(f"image shape entries must be >= 1, got {(ny, nx)}.")
    if crop is None:
        return (0, ny), (0, nx)
    if isinstance(crop, (int, np.integer)):
        try:
            n = _as_int(crop, "crop")  # also rejects bool
        except TypeError as exc:
            raise ValueError(
                "crop must be None, an int size, or ((y0, y1), (x0, x1)); got bool."
            ) from exc
        if n < 1:
            raise ValueError(f"crop size must be >= 1, got {n}.")
        return (0, min(n, ny)), (0, min(n, nx))
    try:
        (y0, y1), (x0, x1) = crop
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"crop must be None, an int size, or ((y0, y1), (x0, x1)); got {crop!r}."
        ) from exc
    try:
        y0, y1, x0, x1 = (
            _as_int(y0, "crop y0"), _as_int(y1, "crop y1"),
            _as_int(x0, "crop x0"), _as_int(x1, "crop x1"),
        )
    except TypeError as exc:
        raise ValueError(
            f"crop bounds must be integers, got {crop!r}."
        ) from exc
    if y0 < 0 or x0 < 0:
        raise ValueError(f"crop starts must be >= 0, got ((y0={y0}, y1={y1}), (x0={x0}, x1={x1})).")
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"crop stops must exceed starts, got ((y0={y0}, y1={y1}), (x0={x0}, x1={x1})).")
    y1c, x1c = min(y1, ny), min(x1, nx)
    if y0 >= y1c or x0 >= x1c:
        raise ValueError(
            f"crop ((y0={y0}, y1={y1}), (x0={x0}, x1={x1})) starts outside "
            f"image shape {(ny, nx)} (empty crop)."
        )
    return (y0, y1c), (x0, x1c)


def crop_arg(text):
    """``--crop`` value: int square size (>= 1), or ``y0,y1,x0,x1``.

    Bounds are dimension-independent here (clipping to the actual
    image happens in :func:`crop_box`); negative values and
    empty/inverted ranges are rejected at parse time.  Lives here
    (with :func:`crop_box`) so the CLI and the sparse-compare sweep
    share one crop implementation.
    """
    if text is None:
        return None
    if isinstance(text, bool):
        raise argparse.ArgumentTypeError(
            "--crop must be an int (square top-left) or y0,y1,x0,x1."
        )
    if isinstance(text, (float, np.floating)):
        # int(16.9) would silently truncate to 16.
        raise argparse.ArgumentTypeError(
            "--crop must be an int (square top-left) or y0,y1,x0,x1."
        )
    if isinstance(text, (int, np.integer)):
        n = int(text)
        if n < 1:
            raise argparse.ArgumentTypeError(f"--crop size must be >= 1, got {n}.")
        return n
    try:
        n = int(text)
    except (TypeError, ValueError):
        try:
            parts = [int(v) for v in str(text).split(",")]
        except ValueError:
            raise argparse.ArgumentTypeError(
                "--crop must be an int (square top-left) or y0,y1,x0,x1."
            ) from None
        if len(parts) != 4:
            raise argparse.ArgumentTypeError(
                "--crop must be an int (square top-left) or y0,y1,x0,x1."
            )
        if any(p < 0 for p in parts):
            raise argparse.ArgumentTypeError(
                f"--crop values must be >= 0, got y0,y1,x0,x1 = {parts}."
            )
        if parts[1] <= parts[0] or parts[3] <= parts[2]:
            raise argparse.ArgumentTypeError(
                f"--crop stops must exceed starts (y0,y1,x0,x1), got {parts}."
            )
        return ((parts[0], parts[1]), (parts[2], parts[3]))
    if n < 1:
        raise argparse.ArgumentTypeError(f"--crop size must be >= 1, got {n}.")
    return n


def apply_crop(data: np.ndarray, crop) -> np.ndarray:
    """Crop the first two axes of ``data`` per :func:`crop_box`."""
    data = np.asarray(data)
    if data.ndim < 2:
        raise ValueError(
            f"apply_crop needs an array with at least 2 axes, got shape {data.shape}."
        )
    (y0, y1), (x0, x1) = crop_box(crop, data.shape[0], data.shape[1])
    return np.ascontiguousarray(data[y0:y1, x0:x1])


def as_cube(data) -> tuple[np.ndarray, bool]:
    """Return ``(data3, was_2d)`` with ``data3`` of shape ``(H, W, C)``."""
    arr = np.asarray(data)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis], True
    if arr.ndim == 3:
        return arr, False
    raise ValueError(
        f"data must be 2-D (image) or 3-D (cube), got shape {arr.shape}."
    )


def _as_bool_mask(value, name: str = "mask") -> np.ndarray:
    """Return ``value`` as a boolean array, rejecting non-boolean dtypes.

    Boolean and integer (0/1-style) arrays are accepted; float/complex/
    string/object dtypes raise ``TypeError`` instead of being coerced
    via ``astype(bool)`` (which would silently map NaN and 0.5 to True).
    """
    arr = np.asarray(value)
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind in "iu":
        return arr.astype(bool)
    raise TypeError(
        f"{name} must be a boolean (or integer 0/1) array, got dtype {arr.dtype}."
    )


def as_mask(mask, data_shape: tuple[int, int, int], data=None) -> np.ndarray:
    """Normalise an observation mask to ``data_shape`` boolean.

    ``None`` means "every finite entry is observed" (zeros count as
    measured).  A 2-D mask (or a singleton-channel ``(H, W, 1)`` mask)
    is broadcast over channels.  When ``data``
    is given, non-finite entries are *never* observed, even if an
    explicit mask marks them observed — matching ``partial_fit`` /
    ``sparse_code``, where such entries are treated as unobserved
    rather than as observed zeros.
    """
    data_arr = None
    if data is not None:
        data_arr = np.asarray(data)
        if data_arr.dtype.kind == "c":
            raise TypeError(
                f"data must be real-valued, got complex dtype {data_arr.dtype}."
            )
    if mask is None:
        if data_arr is None:
            raise ValueError("data is required when mask is None.")
        return np.isfinite(data_arr)
    m = _as_bool_mask(mask)
    if m.ndim == 2 and m.shape == data_shape[:2]:
        m = np.broadcast_to(m[:, :, np.newaxis], data_shape).copy()
    elif m.ndim == 3 and m.shape == data_shape[:2] + (1,):
        # Singleton-channel spatial mask, e.g. loaded from a
        # grayscale image/mask file as (H, W, 1).
        m = np.broadcast_to(m, data_shape).copy()
    elif m.shape != data_shape:
        raise ValueError(
            f"mask shape {m.shape} does not match data shape {data_shape} "
            "(a 2-D (H, W) spatial mask is also accepted)."
        )
    if data_arr is not None:
        m = m & np.isfinite(data_arr)
    return m


__all__ = [
    "PatchGrid",
    "apply_crop",
    "as_cube",
    "as_mask",
    "crop_arg",
    "crop_box",
    "fold_patches",
    "patch_origins",
    "unwrap_batch",
]
