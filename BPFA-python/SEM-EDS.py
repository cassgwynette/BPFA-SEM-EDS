"""
SEM-EDS.py
----------

Open a HyperSpy .hspy SEM-EDS spectrum image and run BPFA reconstruction on the
already-sparse EDS datacube.

The EDS datacube is passed as a 3D array with shape (y, x, energy_channels).
With mask=None every finite entry is observed (zero counts included); pass
an explicit mask to observe only a subset (e.g. the non-zero entries of an
already-sparse datacube).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import hyperspy.api as hs
import numpy as np
import scipy.sparse as sp

# Allow running from the repository root without installing the bpfa package.
REPO_ROOT = Path(__file__).resolve().parents[1]
BPFA_DEP = REPO_ROOT / "BPFA-dep"
if str(BPFA_DEP) not in sys.path:
    sys.path.insert(0, str(BPFA_DEP))

from bpfa import bpfa  # noqa: E402
from bpfa.bpfa_gp import bpfa_gp as _reference_bpfa_gp  # noqa: E402
from bpfa.cov_matrix import cov_matrix  # noqa: E402
from bpfa.vectorize_patch import _patch_origins  # noqa: E402


def _check_mask_budget(mask, n_channels, patch_size, step):
    """Reject masks whose patch support would exceed the entry budget.

    A spatial mask on a many-channel cube expands to
    pixels x channels x patch-overlaps patch entries; rejecting such
    supports up front avoids OOM-killing mid-sampling.
    """
    if mask is None:
        return
    m = np.asarray(mask)
    if m.ndim == 2:
        n_obs_vox = int(np.count_nonzero(m)) * int(n_channels)
    elif m.ndim == 3:
        n_obs_vox = int(np.count_nonzero(m))
    else:
        return  # bpfa() validates ndim itself
    per_voxel = max(1.0, (float(patch_size) / float(max(step, 1))) ** 2)
    est_entries = int(n_obs_vox * per_voxel)
    if est_entries > 100_000_000:
        raise ValueError(
            f"mask would create ~{est_entries:,} patch entries "
            f"(budget 100,000,000); lower the mask ratio, increase "
            f"step, pass an explicit mask (e.g. finite & nonzero entries) "
            f"for sparse EDS data, or subsample nonzero voxels (count mode)"
        )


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
        Optional observation mask. Use None to observe every finite entry
        (zero counts included), a 2D mask (y, x), or an explicit 3D mask
        (y, x, energy_channels) — e.g. finite & non-zero entries for
        already-sparse data.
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

    _check_mask_budget(mask, cube.shape[2], patch_size, step)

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


def load_electron_image(path: str | Path) -> np.ndarray:
    """Load an associated electron image as a 2D float32 array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Electron image not found: {path}")
    signal = hs.load(str(path))
    image = np.asarray(signal.data)
    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D electron image, got shape {image.shape} from {path}."
        )
    return image.astype(np.float32, copy=False)


def _observed_stats(cube: np.ndarray, mask: np.ndarray | None) -> tuple[int, float]:
    """Count observed entries without allocating a full boolean cube.

    For ``mask is None`` (every finite entry observed) the whole
    ``(y, x, energy)`` cube is scanned a few navigation rows at a time, so
    peak extra memory is a single row block rather than a second copy of
    the datacube.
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
            count += int(np.count_nonzero(np.isfinite(block)))

    total = int(np.prod(cube.shape))
    return count, (count / total if total else 0.0)


def _load_fast_bpfa():
    """Import the ``bpfa_fast`` callables, adding its path."""
    fast_dir = REPO_ROOT / "BPFA-python"
    if str(fast_dir) not in sys.path:
        sys.path.insert(0, str(fast_dir))
    import bpfa_fast

    return bpfa_fast.bpfa, bpfa_fast.bpfa_gp


def _bin_electron_to_shape(electron: np.ndarray, target_shape) -> np.ndarray:
    """Block-average an electron image down to the EDS navigation shape.

    The electron image may be acquired at a finer pixel size than the EDS map
    (e.g. exactly 2x2 electron pixels per EDS pixel).  Integer-factor
    mismatches are resolved by block averaging; anything else is an error.
    """
    electron = np.asarray(electron)
    target_shape = tuple(int(x) for x in target_shape)
    if electron.shape == target_shape:
        return electron
    if electron.ndim != 2 or len(target_shape) != 2:
        raise ValueError(
            f"Cannot bin electron image shape {electron.shape} to {target_shape}."
        )
    if electron.shape[0] % target_shape[0] or electron.shape[1] % target_shape[1]:
        raise ValueError(
            "Electron image spatial shape must equal or be an integer multiple "
            f"of the EDS navigation shape {target_shape}, got {electron.shape}."
        )
    fy = electron.shape[0] // target_shape[0]
    fx = electron.shape[1] // target_shape[1]
    if fy == 1 and fx == 1:
        return electron
    h, w = target_shape
    return electron[: h * fy, : w * fx].reshape(h, fy, w, fx).mean(axis=(1, 3))


def _active_patch_origins(ys, xs, n1, n2, patch_size, step=1):
    """Unique patch-origin coordinates covering any observed voxel.

    Origins follow ``_patch_origins`` (stride ``step``, last valid origin
    always included), matching ``vectorize_patch``.
    """
    origins_y = _patch_origins(n1, patch_size, step)
    origins_x = _patch_origins(n2, patch_size, step)
    offs = np.arange(patch_size)
    oy = np.broadcast_to(
        (ys[:, None] - offs[None, :])[:, :, None], (ys.size, patch_size, patch_size)
    ).ravel()
    ox = np.broadcast_to(
        (xs[:, None] - offs[None, :])[:, None, :], (ys.size, patch_size, patch_size)
    ).ravel()
    lut_y = -np.ones(n1, dtype=np.int64); lut_y[origins_y] = np.arange(origins_y.size)
    lut_x = -np.ones(n2, dtype=np.int64); lut_x[origins_x] = np.arange(origins_x.size)
    valid = (oy >= 0) & (oy < n1) & (ox >= 0) & (ox < n2)
    oi = lut_y[np.clip(oy, 0, n1 - 1)]
    oj = lut_x[np.clip(ox, 0, n2 - 1)]
    valid &= (oi >= 0) & (oj >= 0)
    codes = np.unique(oj[valid] * origins_y.size + oi[valid])
    return origins_y[codes % origins_y.size], origins_x[codes // origins_y.size]


def _reconstruct_single_band_active(
    band_data, provided_mask, A_spatial, patch_size, n_iter, rng, gp_fn, R_single,
    step=1,
):
    """Reconstruct one EDS channel with a fixed spatial dictionary.

    Only patches containing at least one observed voxel in this channel are
    passed to the Gibbs sampler (all other patches would be prior draws and
    reconstruct to zero under the sparse usage prior).  This makes the
    per-channel fixed-dictionary reconstruction tractable for a 1024-channel
    cube: most channels touch only a few hundred patches.

    Returns ``(band_reconstruction, losses)``.
    """
    band_data = np.asarray(band_data)
    n1, n2 = band_data.shape
    ps = int(patch_size)
    if provided_mask is None:
        ys, xs = np.nonzero(band_data)
        if ys.size:
            vals = band_data[ys, xs]
            keep = np.isfinite(vals) & (vals != 0)
            ys, xs = ys[keep], xs[keep]
    else:
        ys, xs = np.nonzero(np.asarray(provided_mask, dtype=bool))
    if ys.size == 0:
        return np.zeros((n1, n2), dtype=np.float32), np.empty(0, dtype=float)

    Oy, Ox = _active_patch_origins(ys, xs, n1, n2, ps, step)
    n_active = int(Oy.size)
    p_s = ps * ps
    # Spatial layout matches vectorize_patch: index s = dj*ps + di.
    di = np.arange(p_s) % ps
    dj = np.arange(p_s) // ps
    yy = Oy[:, None] + di[None, :]
    xx = Ox[:, None] + dj[None, :]
    gathered = band_data[yy, xx]
    if provided_mask is None:
        obs = np.isfinite(gathered) & (gathered != 0)
    else:
        obs = np.asarray(provided_mask, dtype=bool)[yy, xx]

    p_idx, s_idx = np.nonzero(obs)
    vals = np.asarray(gathered[obs], dtype=np.float64)
    Xsp = sp.coo_matrix(
        (vals, (s_idx, p_idx)), shape=(p_s, n_active)
    ).tocsc()
    Isp = sp.coo_matrix(
        (np.ones(p_idx.size, dtype=bool), (s_idx, p_idx)), shape=(p_s, n_active)
    ).tocsc()

    A_out, S_mat, Z_mat, _tao, losses = gp_fn(
        Xsp, Isp, R_single, int(A_spatial.shape[1]), ps, n_iter, rng, A_spatial
    )

    rec_patches = (
        np.asarray(A_out) @ (np.asarray(Z_mat) * np.asarray(S_mat)).T
    ).astype(np.float32, copy=False)
    band_rec = np.zeros((n1, n2), dtype=np.float32)
    count = np.zeros((n1, n2), dtype=np.float32)
    for s in range(p_s):
        np.add.at(band_rec, (Oy + di[s], Ox + dj[s]), rec_patches[s])
        np.add.at(count, (Oy + di[s], Ox + dj[s]), np.float32(1.0))
    nzc = count > 0
    band_rec[nzc] /= count[nzc]
    return band_rec, np.asarray(losses, dtype=float)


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
    electron_image_path: str | Path | None = None,
    electron_n_iter: int | None = None,
    electron_step: int | None = None,
    eds_n_iter: int | None = None,
    use_fast: bool = False,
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
        Observation mask passed to BPFA. ``None`` observes every finite
        entry (zero counts included); pass an explicit mask to observe a
        subset (e.g. finite, non-zero values of a sparse datacube).
    seed:
        Random seed used for BPFA's NumPy Generator.
    electron_image_path:
        Optional associated electron image (2D). When provided, BPFA first
        learns a spatial dictionary ``A`` from the electron image, then applies
        that fixed dictionary to reconstruct the EDS datacube.
    electron_n_iter:
        Gibbs iterations for dictionary learning on the electron image.
        Defaults to ``n_iter``.
    electron_step:
        Patch stride for the electron-image dictionary-learning pass. Defaults
        to ``step``.
    eds_n_iter:
        Gibbs iterations for reconstructing the EDS cube with a fixed
        dictionary. Defaults to ``n_iter``.
    use_fast:
        If ``True``, use the ``bpfa_fast`` sampler (float32,
        bounded BLAS threads, Cholesky solves) for dictionary learning and for
        the fixed-dictionary EDS reconstruction.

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

    rng = np.random.default_rng(seed)

    if electron_image_path is not None:
        electron_raw = load_electron_image(electron_image_path)
        electron = _bin_electron_to_shape(electron_raw, cube_shape[:2])
        if np.asarray(electron_raw).shape != np.asarray(electron).shape:
            print(
                "Binned electron image "
                f"{np.asarray(electron_raw).shape} -> {np.asarray(electron).shape} "
                "to match EDS navigation shape."
            )
        del electron_raw

        # Normalise to unit standard deviation so the learned spatial atoms are
        # O(1); the EDS sparse codes absorb the overall scale.
        electron_scale = float(np.std(electron))
        if not np.isfinite(electron_scale) or electron_scale == 0.0:
            electron_scale = 1.0
        electron_norm = (np.asarray(electron, dtype=np.float32) / electron_scale).astype(
            np.float32
        )
        del electron

        e_n_iter = n_iter if electron_n_iter is None else electron_n_iter
        e_step = step if electron_step is None else electron_step
        e_omega = 1.0

        if use_fast:
            fast_bpfa, fast_gp = _load_fast_bpfa()

            def _gp_fn(X, Index, R, K_, ps_, nit_, rng_, Afix_):
                return fast_gp(
                    X, Index, R, K_, ps_, nit_, rng=rng_, method="sparse",
                    fixed_A=Afix_, verbose=False,
                )

            print(
                f"Learning dictionary from electron image (bpfa_fast): "
                f"{electron_image_path} (shape={electron_norm.shape}, "
                f"n_iter={e_n_iter}, K={K}, step={e_step}, scale={electron_scale:.6g})"
            )
            _electron_rec, electron_losses, A_spatial = fast_bpfa(
                electron_norm,
                None,
                patch_size=patch_size,
                n_iter=e_n_iter,
                K=K,
                step=e_step,
                omega=e_omega,
                rng=rng,
                return_losses=True,
                learn_dictionary=True,
                return_dictionary=True,
                verbose=True,
            )
        else:

            def _gp_fn(X, Index, R, K_, ps_, nit_, rng_, Afix_):
                return _reference_bpfa_gp(
                    X, Index, R, K_, ps_, nit_, rng=rng_, method="sparse",
                    fixed_A=Afix_,
                )

            print(
                f"Learning dictionary from electron image: {electron_image_path} "
                f"(shape={electron_norm.shape}, n_iter={e_n_iter}, K={K}, step={e_step}, "
                f"scale={electron_scale:.6g})"
            )
            _electron_rec, electron_losses, A_spatial = bpfa(
                electron_norm,
                None,
                patch_size=patch_size,
                n_iter=e_n_iter,
                K=K,
                step=e_step,
                omega=e_omega,
                rng=rng,
                return_losses=True,
                learn_dictionary=True,
                return_dictionary=True,
            )
        del _electron_rec, electron_norm
        A_spatial = np.asarray(A_spatial)

        e_n_iter_eds = n_iter if eds_n_iter is None else eds_n_iter
        print(
            "Reconstructing EDS cube with fixed electron-learned dictionary "
            f"(n_iter={e_n_iter_eds})"
        )

        reconstructed = np.zeros(cube_shape, dtype=np.float32)
        losses = []
        # Reconstruct band-by-band so the 2D spatial dictionary (P=patch_size^2)
        # learned from the electron image can be applied to each energy channel.
        # Only patches containing an observed voxel in that channel are sampled
        # (see _reconstruct_single_band_active), which keeps this tractable when
        # most of the 1024 channels are empty.  Channels are independent given
        # the shared spatial dictionary, so there is no cross-channel leakage.
        R_single, _Ron, _Rn = cov_matrix(
            np.array([1.0]),
            1.0,
            patch_size,
            np.zeros(patch_size**2, dtype=bool),
        )
        n_nonempty = 0
        for band in range(cube_shape[2]):
            if mask is None:
                band_provided = None
            elif np.asarray(mask).ndim == 2:
                band_provided = mask
            else:
                band_provided = np.asarray(mask)[:, :, band]

            rec_band, band_losses = _reconstruct_single_band_active(
                cube[:, :, band],
                band_provided,
                A_spatial,
                patch_size,
                e_n_iter_eds,
                rng,
                _gp_fn,
                R_single,
                step=step,
            )
            if band_losses.size:
                n_nonempty += 1
                losses.append(float(band_losses[-1]))
                reconstructed[:, :, band] = rec_band
            if (band + 1) % 128 == 0 or band == cube_shape[2] - 1:
                print(
                    f"  reconstructed band {band + 1}/{cube_shape[2]} "
                    f"({n_nonempty} nonempty so far)",
                    flush=True,
                )

        if not losses:
            losses = [0.0]
        dictionary_source = str(electron_image_path)
    else:
        _check_mask_budget(mask, cube_shape[2], patch_size, step)
        holder = [cube]
        del cube
        if use_fast:
            fast_bpfa, _fast_gp = _load_fast_bpfa()
            reconstructed, losses = fast_bpfa(
                holder.pop(),
                mask,
                patch_size=patch_size,
                n_iter=n_iter,
                K=K,
                step=step,
                omega=omega,
                rng=rng,
                return_losses=True,
                verbose=True,
            )
        else:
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
        dictionary_source = None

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
        "BPFA.mask", "all_finite" if mask is None else "provided"
    )
    if dictionary_source is not None:
        out_signal.metadata.set_item("BPFA.dictionary_source", dictionary_source)
        out_signal.metadata.set_item("BPFA.electron_scale", float(electron_scale))
        out_signal.metadata.set_item("BPFA.electron_n_iter", int(e_n_iter))
        out_signal.metadata.set_item("BPFA.electron_step", int(e_step))
        out_signal.metadata.set_item("BPFA.eds_n_iter", int(e_n_iter_eds))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_signal.save(str(output_path), overwrite=overwrite)

    result = {
        "input": str(input_path),
        "output": str(output_path),
        "shape": cube_shape,
        "dtype": cube_dtype,
        "observed_fraction": observed_fraction,
        "observed_count": observed_count,
        "losses": [float(x) for x in losses],
    }
    if dictionary_source is not None:
        result["dictionary_source"] = dictionary_source
    return result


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
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use the bpfa_fast sampler for speed.",
    )
    parser.add_argument(
        "--electron-image",
        default=None,
        help=(
            "Associated 2D electron image .hspy. When provided, learn a spatial "
            "dictionary from this image and reconstruct the EDS cube with that "
            "fixed dictionary (per energy channel)."
        ),
    )
    parser.add_argument(
        "--electron-iter",
        type=int,
        default=None,
        help="Iterations for electron-image dictionary learning (default: --iter).",
    )
    parser.add_argument(
        "--electron-step",
        type=int,
        default=None,
        help="Patch stride for electron-image dictionary learning (default: --step).",
    )
    parser.add_argument(
        "--eds-iter",
        type=int,
        default=None,
        help="Iterations for EDS reconstruction with fixed dictionary (default: --iter).",
    )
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
        electron_image_path=args.electron_image,
        electron_n_iter=args.electron_iter,
        electron_step=args.electron_step,
        eds_n_iter=args.eds_iter,
        use_fast=args.fast,
    )

    print(f"Input:             {result['input']}")
    print(f"Output:            {result['output']}")
    print(f"Shape:             {result['shape']}")
    print(f"Observed fraction: {result['observed_fraction']:.6g}")
    print(f"Observed count:    {result['observed_count']}")
    print(f"Final loss (MSE):  {result['losses'][-1]:.6g}")
    if "dictionary_source" in result:
        print(f"Dictionary source: {result['dictionary_source']}")


if __name__ == "__main__":
    main()
