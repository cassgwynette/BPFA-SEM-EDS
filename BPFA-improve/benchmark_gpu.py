"""End-to-end timing: CPU (bpfa_fast) vs GPU (bpfa_gpu) sparse sampler.

Synthetic CSC supports with the same (P, N, K, nnz) as representative cases.
Run with the GPU venv python::

    /home/cassandra/bpfa-gpu-venv/bin/python benchmark_gpu.py [--preset kv2|eds|medium] [--iters N]
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "BPFA-python"))

import bpfa as ref  # noqa: E402
import bpfa_fast as fast  # noqa: E402
from bpfa_gpu import bpfa_gp_gpu  # noqa: E402

PRESETS = {
    "medium": dict(P=400, N=9025, K=64, nnz=363_100, nband=100, iters=2),
    "eds": dict(P=1024, N=16129, K=128, nnz=1_707_520, nband=256, iters=2),
    "kv2": dict(P=4096, N=784_641, K=128, nnz=111_164, nband=1024, iters=2),
}


def build(cfg):
    rng = np.random.default_rng(0)
    rows = rng.integers(0, cfg["P"], cfg["nnz"])
    cols = rng.integers(0, cfg["N"], cfg["nnz"])
    vals = rng.random(cfg["nnz"]).astype(np.float32)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(cfg["P"], cfg["N"])).tocsc()
    Index = sp.coo_matrix(
        (np.ones(cfg["nnz"], dtype=bool), (rows, cols)), shape=(cfg["P"], cfg["N"])
    ).tocsc()
    R, _, _ = ref.cov_matrix(
        np.arange(1, cfg["nband"] + 1, dtype=float),
        float(cfg["nband"]),
        2,
        np.zeros(cfg["P"], dtype=bool),
    )
    return X, Index, R


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=sorted(PRESETS), default="kv2")
    p.add_argument("--iters", type=int)
    p.add_argument("--skip-cpu", action="store_true")
    args = p.parse_args()
    cfg = PRESETS[args.preset]
    n_iter = args.iters or cfg["iters"]
    X, Index, R = build(cfg)
    print(
        f"preset={args.preset} P={cfg['P']} N={cfg['N']} K={cfg['K']} "
        f"nnz={Index.nnz} iters={n_iter}"
    )

    if not args.skip_cpu:
        gc.collect()
        t0 = time.perf_counter()
        out = fast.bpfa_gp(
            X, Index, R, cfg["K"], 2, n_iter,
            rng=np.random.default_rng(1), method="sparse",
            dtype=np.float32, blas_threads=1,
        )
        print(f"CPU float32/1thread: {(time.perf_counter()-t0)/n_iter:8.3f} s/iter  "
              f"MSE={out[4][-1]:.6g} finite={np.all(np.isfinite(out[0]))}")
        del out
        gc.collect()

    gc.collect()
    t0 = time.perf_counter()
    out = bpfa_gp_gpu(X, Index, R, cfg["K"], 2, n_iter, seed=1, verbose=True)
    elapsed = time.perf_counter() - t0
    print(f"GPU XPU float32:     {elapsed/n_iter:8.3f} s/iter  "
          f"MSE={out[4][-1]:.6g} finite={np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[1]))}")


if __name__ == "__main__":
    main()
