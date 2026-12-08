"""Micro-benchmarks: XPU kernels used by the GPU sampler vs NumPy CPU.

Run with the GPU venv python, e.g.::

    /home/cassandra/bpfa-gpu-venv/bin/python microbench_gpu.py
"""

from __future__ import annotations

import time

import numpy as np
import torch


def _bench(fn, reps=5, sync=None):
    fn()
    if sync:
        sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync:
        sync()
    return (time.perf_counter() - t0) / reps


def main():
    print("torch", torch.__version__)
    print("xpu available:", torch.xpu.is_available())
    if not torch.xpu.is_available():
        return
    print("device:", torch.xpu.get_device_name(0))
    dev = "xpu"
    sync = torch.xpu.synchronize
    rng = np.random.default_rng(0)

    for nband in (100, 256, 1024):
        nb = 4
        M = rng.standard_normal((nb, nband, nband)).astype(np.float32)
        A_np = np.einsum("bij,bkj->bik", M, M) + nband * np.eye(nband, dtype=np.float32)
        A = torch.from_numpy(A_np).to(dev)
        b_np = rng.standard_normal((nb, nband, 1)).astype(np.float32)
        b = torch.from_numpy(b_np).to(dev)

        t_gpu_chol = _bench(lambda: torch.linalg.cholesky(A), reps=3, sync=sync)
        L = torch.linalg.cholesky(A)
        t_gpu_solve = _bench(lambda: torch.cholesky_solve(b, L), reps=5, sync=sync)
        t_gpu_tri = _bench(lambda: torch.linalg.solve_triangular(L.mH, b, upper=True), reps=5, sync=sync)

        def cpu_chol():
            for i in range(nb):
                np.linalg.cholesky(A_np[i].astype(np.float64))

        t_cpu_chol = _bench(cpu_chol, reps=3)
        print(
            f"nband={nband:5d} batched chol x{nb}: GPU {t_gpu_chol*1e3:8.2f} ms | "
            f"CPU(64,np) {t_cpu_chol*1e3:8.2f} ms | solve GPU {t_gpu_solve*1e3:7.2f} ms | "
            f"tri GPU {t_gpu_tri*1e3:7.2f} ms"
        )

    # Scatter / gather at 2 kV scale
    nnz, P, N, K = 111_164, 4096, 784_641, 128
    rows = torch.from_numpy(rng.integers(0, P, nnz)).to(dev)
    cols = torch.from_numpy(rng.integers(0, N, nnz)).to(dev)
    vals = torch.rand(nnz, device=dev)
    At = torch.rand(K, P, device=dev)
    Bt = torch.rand(K, N, device=dev)

    def scatter_rows():
        out = torch.zeros(P, device=dev)
        out.index_add_(0, rows, vals)
        return out

    def scatter_cols():
        out = torch.zeros(N, device=dev)
        out.index_add_(0, cols, vals)
        return out

    print(f"index_add nnz->{P}: {_bench(scatter_rows, reps=20, sync=sync)*1e3:.2f} ms")
    print(f"index_add nnz->{N}: {_bench(scatter_cols, reps=20, sync=sync)*1e3:.2f} ms")
    print(f"gather At[j][rows]: {_bench(lambda: At[3][rows], reps=20, sync=sync)*1e3:.2f} ms")
    print(f"gather Bt[j][cols]: {_bench(lambda: Bt[3][cols], reps=20, sync=sync)*1e3:.2f} ms")
    print(f"randn(N): {_bench(lambda: torch.randn(N, device=dev), reps=20, sync=sync)*1e3:.2f} ms")
    print(f"rand(N): {_bench(lambda: torch.rand(N, device=dev), reps=20, sync=sync)*1e3:.2f} ms")
    x = torch.rand(N, device=dev)
    print(f"exp(N): {_bench(lambda: torch.exp(x), reps=20, sync=sync)*1e3:.2f} ms")


if __name__ == "__main__":
    main()
