#!/usr/bin/env python
"""Run BPFA reconstruction with the standalone C++ / OpenCL sampler.

The heavy lifting (Gibbs sampler + patch folding) runs in the ``bpfa_opencl``
binary next to this script; this driver handles I/O only: it loads a
``.hspy``/``.h5`` or ``.npy`` cube, vectorises patches with the reference
``bpfa.vectorize_patch``, writes a binary problem dump, invokes the binary,
and writes the reconstructed cube (``.hspy`` when the input was HyperSpy,
otherwise ``.npy``).

Examples
--------
SEM-EDS cube (mask inferred from non-zero entries)::

    python run_opencl.py input.hspy --output reconstruction.hspy --iters 100

Random-mask test on a NumPy cube::

    python run_opencl.py cube.npy --output recon.npy --mask-ratio 0.1 --iters 20
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Locate the reference bpfa package (BPFA-python checkout) for vectorize/cov.
try:
    import bpfa  # noqa: F401
except ImportError:
    _here = Path(__file__).resolve()
    for _cand in (
        os.environ.get("BPFA_PYTHON_PATH", ""),
        str(_here.parents[2] / "BPFA-python") if len(_here.parents) > 2 else "",
        str(_here.parent / "BPFA-python"),
        str(Path.cwd() / "BPFA-python"),
        "/home/cassandra/CompressedImaging/BPFA-python",
    ):
        if _cand and Path(_cand).is_dir():
            sys.path.insert(0, _cand)
            break

from bpfa.cov_matrix import cov_matrix  # noqa: E402
from bpfa.vectorize_patch import vectorize_patch  # noqa: E402


def load_cube(path: Path):
    """Return (cube ndarray, hyperspy signal or None)."""
    if path.suffix == ".npy":
        return np.load(path), None
    import hyperspy.api as hs

    signal = hs.load(str(path))
    return np.asarray(signal.data), signal


def save_cube(path: Path, cube: np.ndarray, signal, meta: dict) -> None:
    if path.suffix == ".npy":
        np.save(path, cube)
        return
    if signal is None:
        raise ValueError(
            "writing .hspy output requires a HyperSpy input signal; "
            "use a .npy output instead"
        )
    signal.data = np.asarray(cube, dtype=np.float32)
    for key, val in meta.items():
        signal.metadata.set_item(key, val)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal.save(str(path), overwrite=True)


def support_arrays(X, Index):
    """(rows, cols, xvals) of the observed support in CSC order."""
    Index = Index.tocsc(copy=True)
    Index.eliminate_zeros()
    Index.sort_indices()
    P, N = Index.shape
    rows = Index.indices.astype(np.int32)
    cols = np.repeat(np.arange(N, dtype=np.int32), np.diff(Index.indptr))
    if sp.issparse(X):
        Xc = X.tocsc(copy=True)
        Xc.sort_indices()
        if (
            Xc.shape == Index.shape
            and np.array_equal(Xc.indptr, Index.indptr)
            and np.array_equal(Xc.indices, Index.indices)
        ):
            xvals = np.asarray(Xc.data, dtype=np.float32)
        else:
            xvals = np.asarray(Xc[rows, cols], dtype=np.float32).ravel()
    else:
        xvals = np.asarray(X[rows, cols], dtype=np.float32)
    return rows, cols, np.ascontiguousarray(xvals, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="input .hspy/.h5 or .npy cube (y, x[, bands])")
    ap.add_argument("--output", required=True, help="output .hspy or .npy")
    ap.add_argument("--iters", type=int, default=100, dest="n_iter")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--patch-size", type=int, default=2, dest="patch_size")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--omega", type=float, default=None)
    ap.add_argument("--mask-ratio", type=float, default=None, dest="mask_ratio",
                    help="if set, observe this random fraction of pixels")
    ap.add_argument("--mask-seed", type=int, default=0, dest="mask_seed")
    ap.add_argument("--binary", default=str(Path(__file__).resolve().parent / "bpfa_opencl"))
    args = ap.parse_args()

    t_start = time.perf_counter()
    in_path = Path(args.input)
    out_path = Path(args.output)
    cube, signal = load_cube(in_path)
    squeeze = cube.ndim == 2
    cube3 = cube[:, :, None] if squeeze else cube
    n1, n2, nband = cube3.shape
    print(f"Input: {in_path} shape={cube.shape} dtype={cube.dtype}", flush=True)

    mask = None
    if args.mask_ratio is not None:
        rngm = np.random.default_rng(args.mask_seed)
        mask = rngm.random((n1, n2)) < args.mask_ratio

    X, Index, Itab, Jtab = vectorize_patch(
        cube3, mask, args.patch_size, args.step, sparse=True
    )
    rows, cols, xvals = support_arrays(X, Index)
    nnz = int(rows.size)
    P, N = Index.shape
    omega = float(args.omega) if args.omega is not None else float(nband)
    del X, Index, cube, cube3
    if signal is not None:
        # Free the (multi-GB) input cube before the binary runs; the
        # reconstruction replaces signal.data on save. Mirrors SEM-EDS.py.
        signal.data = None
    print(f"Patches: P={P} N={N} nnz={nnz} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path = out_path.parent / (out_path.stem + ".opencl_dump.bin")
    recon_path = out_path.parent / (out_path.stem + ".opencl_recon.bin")
    with open(dump_path, "wb") as f:
        f.write(struct.pack("<9id", P, N, args.K, nnz, args.patch_size,
                            n1, n2, len(Itab), len(Jtab), omega))
        rows.tofile(f)
        cols.tofile(f)
        xvals.tofile(f)
        np.asarray(Itab, dtype=np.int32).tofile(f)
        np.asarray(Jtab, dtype=np.int32).tofile(f)

    cmd = [args.binary, "--run", str(dump_path), str(recon_path),
           f"--iters={args.n_iter}"]
    print("Running:", " ".join(cmd), flush=True)
    t_bin = time.perf_counter()
    try:
        subprocess.run(cmd, check=True)
    finally:
        bin_time = time.perf_counter() - t_bin
        dump_path.unlink(missing_ok=True)
    print(f"Binary elapsed: {bin_time:.1f}s", flush=True)

    with open(recon_path, "rb") as f:
        H, W, B = struct.unpack("<3i", f.read(12))
        rec = np.fromfile(f, dtype=np.float32).reshape(H, W, B)
    recon_path.unlink(missing_ok=True)
    if squeeze:
        rec = rec[:, :, 0]

    meta = {
        "BPFA.implementation": "cpp_opencl",
        "BPFA.n_iter": args.n_iter,
        "BPFA.K": args.K,
        "BPFA.patch_size": args.patch_size,
        "BPFA.step": args.step,
        "BPFA.omega": omega,
    }
    save_cube(out_path, rec, signal, meta)
    print(f"Wrote {out_path} shape={rec.shape} dtype={rec.dtype}")
    print(f"Total elapsed: {time.perf_counter()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
