"""Benchmark the reference BPFA sampler against ``bpfa_fast``.

The benchmark times only the Gibbs sweep (patch vectorisation is excluded) so
the comparison is like-for-like.  It also reports the final observed-entry MSE,
which should be close across implementations.

Examples
--------
Medium problem (default)::

    python benchmark.py

EDS-like problem (128x128 pixels, 256 channels, K=128)::

    python benchmark.py --preset eds

Skip the potentially very slow "reference with default BLAS threads" run::

    python benchmark.py --preset eds --skip-original-default
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpfa as ref  # noqa: E402
import bpfa_fast as fast  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic data (same construction as BPFA-python/demo.py)
# ---------------------------------------------------------------------------

def _smooth_field(n1, n2, rng, n_coeff=6):
    y = np.zeros((n1, n2))
    x1 = np.linspace(0, 1, n1)
    x2 = np.linspace(0, 1, n2)
    for _ in range(n_coeff):
        f1 = rng.integers(1, 4)
        f2 = rng.integers(1, 4)
        y += rng.uniform(-1, 1) * np.cos(
            2 * np.pi * (f1 * x1[:, None] + f2 * x2[None, :])
        )
    y -= y.min()
    if y.max() > 0:
        y /= y.max()
    return y


def make_synthetic_hsi(n1, n2, n_band, n_end=3, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    bands = np.arange(n_band)
    spectra = np.stack(
        [
            np.exp(-0.5 * ((bands - rng.uniform(0, n_band)) / (n_band / 4)) ** 2)
            + 0.5
            * np.exp(-0.5 * ((bands - rng.uniform(0, n_band)) / (n_band / 8)) ** 2)
            for _ in range(n_end)
        ]
    )
    spectra /= spectra.max(axis=1, keepdims=True)
    maps = np.stack([_smooth_field(n1, n2, rng) for _ in range(n_end)])
    hsi = np.zeros((n1, n2, n_band))
    for k in range(n_end):
        hsi += maps[k][:, :, None] * spectra[k][None, None, :]
    hsi += 0.01 * rng.standard_normal(hsi.shape)
    return hsi


# ---------------------------------------------------------------------------
# Problem setup
# ---------------------------------------------------------------------------

def build_problem(args):
    rng = np.random.default_rng(args.seed)
    Y = make_synthetic_hsi(args.n1, args.n2, args.n_band, rng=rng)
    mask = rng.random((args.n1, args.n2)) < args.mask_ratio

    X, Index, Itab, Jtab = ref.vectorize_patch(
        Y, mask, args.patch_size, args.step, sparse=True
    )
    P = args.patch_size ** 2 * args.n_band
    n_patches = len(Itab) * len(Jtab)
    if X.nnz > 0.35 * P * n_patches:
        X = X.toarray()

    band_indices = np.arange(1, args.n_band + 1, dtype=float)
    miss = np.zeros(P, dtype=bool)
    R, _, _ = ref.cov_matrix(band_indices, float(args.n_band), args.patch_size, miss)
    return X, Index, R


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def _time(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def run_reference(X, Index, R, args, threads):
    def call():
        kwargs = dict(
            K=args.K,
            patch_size=args.patch_size,
            n_iter=args.iters,
            rng=np.random.default_rng(args.seed + 1),
            method="sparse",
        )
        if threads is None:
            return ref.bpfa_gp(X, Index, R, **kwargs)
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=threads):
            return ref.bpfa_gp(X, Index, R, **kwargs)

    # The reference sampler prints every iteration; keep the table readable.
    with contextlib.redirect_stdout(io.StringIO()):
        return _time(call)


def run_fast(X, Index, R, args, dtype, threads):
    def call():
        return fast.bpfa_gp(
            X,
            Index,
            R,
            args.K,
            args.patch_size,
            args.iters,
            rng=np.random.default_rng(args.seed + 1),
            method="sparse",
            dtype=dtype,
            blas_threads=threads,
        )

    return _time(call)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

PRESETS = {
    "small": dict(n1=48, n2=48, n_band=24, K=32, iters=5),
    "medium": dict(n1=96, n2=96, n_band=100, K=64, iters=3),
    "eds": dict(n1=128, n2=128, n_band=256, K=128, iters=2),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), default="medium")
    p.add_argument("--n1", type=int)
    p.add_argument("--n2", type=int)
    p.add_argument("--n-band", type=int, dest="n_band")
    p.add_argument("--patch-size", type=int, default=2, dest="patch_size")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--K", type=int)
    p.add_argument("--mask-ratio", type=float, default=0.10, dest="mask_ratio")
    p.add_argument("--iters", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--skip-original-default",
        action="store_true",
        help="Do not run the reference sampler with default BLAS threads.",
    )
    p.add_argument(
        "--skip-fast-float64",
        action="store_true",
        help="Do not run the float64 fast variant.",
    )
    args = p.parse_args(argv)

    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main(argv=None):
    args = parse_args(argv)
    X, Index, R = build_problem(args)

    print(
        f"problem: {args.n1}x{args.n2}x{args.n_band}, patch={args.patch_size}, "
        f"K={args.K}, mask={args.mask_ratio:.0%}, iters={args.iters}"
    )
    print(
        f"support: P={X.shape[0]}, N={X.shape[1]}, nnz={Index.nnz}, "
        f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', 'unset')}"
    )
    print()

    variants = []
    if not args.skip_original_default:
        variants.append(("reference / default BLAS", None, "reference"))
    variants.append(("reference / 1 BLAS thread", 1, "reference"))
    if not args.skip_fast_float64:
        variants.append(("fast float64 / 1 thread", 1, np.float64))
    variants.append(("fast float32 / 1 thread", 1, np.float32))

    results = []
    for label, threads, kind in variants:
        print(f"running {label} ...", flush=True)
        if kind == "reference":
            elapsed, out = run_reference(X, Index, R, args, threads)
            dtype_label = "float64"
        else:
            elapsed, out = run_fast(X, Index, R, args, kind, threads)
            dtype_label = np.dtype(kind).name
        losses = out[4]
        results.append(
            (label, dtype_label, threads, elapsed / args.iters, float(losses[-1]))
        )
        print(f"  {elapsed / args.iters:.3f} s/iter, final MSE {losses[-1]:.6g}")

    baseline = results[0][3]
    print()
    header = f"{'variant':34s} {'dtype':8s} {'threads':>7s} {'s/iter':>10s} {'speedup':>8s} {'final MSE':>12s}"
    print(header)
    print("-" * len(header))
    for label, dtype_label, threads, per_iter, mse in results:
        speed = baseline / per_iter if per_iter else float("inf")
        thr = "default" if threads is None else str(threads)
        print(
            f"{label:34s} {dtype_label:8s} {thr:>7s} {per_iter:10.3f} "
            f"{speed:7.2f}x {mse:12.6g}"
        )


if __name__ == "__main__":
    main()
