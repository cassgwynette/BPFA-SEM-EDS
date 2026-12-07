"""
SEM-EDS.py
----------

Open a HyperSpy .hspy SEM-EDS spectrum image and run BPFA reconstruction on the
already-sparse EDS datacube.

The EDS datacube is passed as a 3D array with shape (y, x, energy_channels).
Because SEM-EDS spectra are typically sparse, the observation mask can be
inferred automatically from non-zero/finite entries by passing mask=None to
BPFA.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import hyperspy.api as hs
import numpy as np

# Allow running from the repository root without installing BPFA-python as a package.
REPO_ROOT = Path(__file__).resolve().parent
BPFA_PYTHON = REPO_ROOT / "BPFA-python"
if str(BPFA_PYTHON) not in sys.path:
    sys.path.insert(0, str(BPFA_PYTHON))

from bpfa import bpfa  # noqa: E402


def load_sem_eds_hspy(path: str | Path):
    """Load a .hspy file and return the HyperSpy signal and its 3D data cube.

    Parameters
    ----------
    path:
        Path to a HyperSpy .hspy file containing an SEM-EDS spectrum image.

    Returns
    -------
    signal:
        Loaded HyperSpy signal.
    cube:
        NumPy array with shape (navigation_y, navigation_x, signal_channels).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    signal = hs.load(str(path))
    cube = np.asarray(signal.data)

    if cube.ndim != 3:
        raise ValueError(
            f"Expected a 3D SEM-EDS datacube (y, x, energy), got shape {cube.shape}."
        )

    return signal, cube


def bpfa_reconstruct_sem_eds(
    cube: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    patch_size: int = 2,
    n_iter: int = 100,
    K: int = 128,
    step: int = 1,
    omega: float | None = None,
    rng: np.random.Generator | None = None,
    return_losses: bool = False,
):
    """Run BPFA on an SEM-EDS datacube.

    Parameters
    ----------
    cube:
        3D EDS datacube with shape (y, x, energy_channels).
    mask:
        Optional observation mask. Use None for already-sparse data (mask
        inferred from finite, non-zero entries), a 2D mask (y, x), or a 3D
        mask (y, x, energy_channels).
    patch_size, n_iter, K, step, omega, rng, return_losses:
        Passed through to ``bpfa.bpfa``.

    Returns
    -------
    Reconstructed cube, or (reconstructed cube, losses) when
    ``return_losses=True``.
    """
    # Read the cube in its native dtype.  The low-memory BPFA path reads a
    # sparse integer EDS cube directly and reconstructs in float32, so there is
    # no need to materialise a full float32/float64 copy of the datacube.
    cube = np.asarray(cube)
    if cube.ndim != 3:
        raise ValueError(
            f"Expected cube shape (y, x, energy_channels), got {cube.shape}."
        )

    if omega is None:
        omega = float(cube.shape[2])

    return bpfa(
        cube,
        mask,
        patch_size=patch_size,
        n_iter=n_iter,
        K=K,
        step=step,
        omega=omega,
        rng=rng,
        return_losses=return_losses,
    )


def _observed_stats(cube: np.ndarray, mask: np.ndarray | None) -> tuple[int, float]:
    """Count observed entries without allocating a full boolean cube.

    For an inferred mask (``mask is None``) the whole ``(y, x, energy)`` cube
    is scanned a few navigation rows at a time, so peak extra memory is a
    single row block rather than a second copy of the datacube.
    """
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim == 2:
            if m.shape != cube.shape[:2]:
                raise ValueError(
                    f"2D mask must have shape {cube.shape[:2]}, got {m.shape}."
                )
            spatial = int(np.count_nonzero(m))
            count = spatial * cube.shape[2]
        elif m.ndim == 3:
            if m.shape != cube.shape:
                raise ValueError(
                    f"3D mask must have shape {cube.shape}, got {m.shape}."
                )
            count = int(np.count_nonzero(m))
        else:
            raise ValueError(f"mask must be 2D or 3D, got ndim={m.ndim}.")
    else:
        count = 0
        # Process ~64 navigation rows at a time; for the 2 kV EDS cube this
        # keeps the temporary under ~50 MB instead of ~800 MB.
        for start in range(0, cube.shape[0], 64):
            block = cube[start : start + 64]
            count += int(np.count_nonzero(np.isfinite(block) & (block != 0)))

    total = int(np.prod(cube.shape))
    return count, (count / total if total else 0.0)


def process_sem_eds_hspy(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    mask: np.ndarray | None = None,
    patch_size: int = 2,
    n_iter: int = 100,
    K: int = 128,
    step: int = 1,
    omega: float | None = None,
    seed: int = 0,
    overwrite: bool = False,
):
    """Load an SEM-EDS .hspy file, reconstruct with BPFA, and optionally save.

    Parameters
    ----------
    input_path:
        Input .hspy SEM-EDS spectrum image.
    output_path:
        Where to save the reconstructed .hspy file. Defaults to
        ``<input>_bpfa.hspy`` next to the input.
    mask:
        Observation mask passed to BPFA. ``None`` infers observed entries from
        finite, non-zero values in the sparse datacube.
    seed:
        Random seed used for BPFA's NumPy Generator.

    Returns
    -------
    dict
        Summary including input/output paths, shape, sparsity, and loss values.
    """
    input_path = Path(input_path)
    signal, cube = load_sem_eds_hspy(input_path)

    if output_path is None:
        output_path = input_path.with_name(f"{input_path.stem}_bpfa.hspy")
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists: {output_path}. Use overwrite=True to replace it."
        )

    cube_shape = tuple(int(x) for x in cube.shape)
    cube_dtype = str(cube.dtype)

    observed_count, observed_fraction = _observed_stats(cube, mask)

    # Drop the signal's reference to the loaded cube, then hand the only
    # remaining reference to BPFA.  The low-memory path reads the native
    # (integer) cube in place and frees it right after sparse patch extraction
    # -- well before Gibbs sampling and the full-size reconstruction allocate
    # their own arrays -- so no full float copy of the datacube is ever made.
    signal.data = None

    if omega is None:
        omega = float(cube_shape[2])

    holder = [cube]
    del cube

    rng = np.random.default_rng(seed)
    reconstructed, losses = bpfa(
        holder.pop(),
        mask,
        patch_size=patch_size,
        n_iter=n_iter,
        K=K,
        step=step,
        omega=omega,
        rng=rng,
        return_losses=True,
    )

    # Reuse the loaded signal rather than deep-copying its large data array.
    out_signal = signal
    out_signal.data = np.asarray(reconstructed, dtype=np.float32)
    out_signal.metadata.General.title = (
        f"{out_signal.metadata.General.title} (BPFA reconstruction)"
        if out_signal.metadata.has_item("General.title")
        else f"{input_path.stem} (BPFA reconstruction)"
    )
    out_signal.metadata.set_item("BPFA.patch_size", patch_size)
    out_signal.metadata.set_item("BPFA.n_iter", n_iter)
    out_signal.metadata.set_item("BPFA.K", K)
    out_signal.metadata.set_item("BPFA.step", step)
    out_signal.metadata.set_item("BPFA.omega", float(omega))
    out_signal.metadata.set_item("BPFA.seed", seed)
    out_signal.metadata.set_item(
        "BPFA.mask", "inferred_nonzero_finite" if mask is None else "provided"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_signal.save(str(output_path), overwrite=overwrite)

    return {
        "input": str(input_path),
        "output": str(output_path),
        "shape": cube_shape,
        "dtype": cube_dtype,
        "observed_fraction": observed_fraction,
        "observed_count": observed_count,
        "losses": [float(x) for x in losses],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct a sparse SEM-EDS .hspy datacube using BPFA."
    )
    parser.add_argument("input", help="Input .hspy SEM-EDS spectrum image")
    parser.add_argument(
        "--output",
        default=None,
        help="Output .hspy path (default: <input>_bpfa.hspy)",
    )
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--iter", type=int, default=100, dest="n_iter")
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--omega", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    result = process_sem_eds_hspy(
        args.input,
        args.output,
        mask=None,
        patch_size=args.patch_size,
        n_iter=args.n_iter,
        K=args.K,
        step=args.step,
        omega=args.omega,
        seed=args.seed,
        overwrite=args.overwrite,
    )

    print(f"Input:             {result['input']}")
    print(f"Output:            {result['output']}")
    print(f"Shape:             {result['shape']}")
    print(f"Observed fraction: {result['observed_fraction']:.6g}")
    print(f"Observed count:    {result['observed_count']}")
    print(f"Final loss (MSE):  {result['losses'][-1]:.6g}")


if __name__ == "__main__":
    main()
