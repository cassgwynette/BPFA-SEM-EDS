# GPU prototype (Intel Arc B390 / PyTorch XPU)

Experimental GPU backend for the BPFA sparse Gibbs sampler, targeting the
integrated **Intel Arc B390** (Panther Lake, 96 compute units, ~13.8 GiB
shared memory) via **PyTorch XPU** (Level Zero / oneAPI Unified Runtime).

The CPU package in `bpfa_fast/` is unchanged and remains the default. This
prototype lives alongside it and is only used when explicitly selected.

## Files

| file | purpose |
| --- | --- |
| `bpfa_gpu/bpfa_gp_gpu.py` | device-resident GPU sampler (`bpfa_gp_gpu`) |
| `microbench_gpu.py` | XPU kernel micro-benchmarks vs NumPy CPU |
| `benchmark_gpu.py` | end-to-end CPU vs GPU timing (medium / eds / kv2 presets) |

## Environment setup

The GPU stack is **not** installed in the project venv (and installing it there
would be invasive), so the prototype uses an isolated venv:

```bash
uv venv --python /home/cassandra/CompressedImaging/.venv/bin/python /home/cassandra/bpfa-gpu-venv
uv pip install --python /home/cassandra/bpfa-gpu-venv/bin/python 'torch==2.9.1+xpu' \
    numpy scipy threadpoolctl h5py \
    --index-url https://download.pytorch.org/whl/xpu \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match
```

Verified on this machine: `torch 2.9.1+xpu`, `torch.xpu.is_available() == True`,
device `Intel(R) Arc(TM) B390 GPU` (96 EUs, driver 26.40).

Note: Numba cannot target Intel GPUs, and there is no CUDA path on this
hardware; PyTorch XPU is the lowest-friction option. oneMKL/sycl-rt, Level Zero
loader and `pytorch-triton-xpu` come in as wheels' dependencies.

## Design

* All state (`A`, `S`, `Z`, residual, support indices) stays on the device;
  only hyper-parameter scalars cross the bus each iteration.
* `A`/`S`/`Z` use atom-major layout `(K,P)` / `(K,N)` so each atom is contiguous.
* Per-atom `bincount` → `index_add_` scatters over the full observation support
  (zero-weighted outside the atom's active set), avoiding boolean subset
  indexing and host synchronisation.
* The `patch_size**2` posterior blocks use one batched Cholesky; the mean uses
  two triangular solves (faster than `cholesky_solve` on XPU in micro-benchmarks)
  and the draw `L.T x = eps` via `solve_triangular`.
* float32 only. Sparse method only. No GPU reconstruction/folding yet (folding
  stays on the CPU path).
* Statistically equivalent to the CPU sampler, not bit-identical (different RNG
  streams; `index_add` atomic ordering).

## Micro-benchmarks (XPU vs NumPy CPU)

Batched Cholesky, 4 blocks (sequential CPU loop, float64):

| nband | GPU batched x4 | CPU x4 | GPU tri-solve x4 |
| ---: | ---: | ---: | ---: |
| 100 | 3.19 ms | 0.17 ms | 0.07 ms |
| 256 | 15.92 ms | 3.99 ms | 0.24 ms |
| 1024 | 57.01 ms | 119.45 ms | 2.23 ms |

Other kernels at 2 kV scale are very fast: `index_add` nnz→P 0.09 ms,
nnz→N 0.14 ms; gathers 0.04–0.06 ms; `randn(N)` 0.09 ms; `exp(N)` 0.11 ms.
At EDS scale (`nnz=1.62M`) scatter→P slows to 2.76 ms due to atomic contention
(1.6M updates into 1024 bins).

Key ops (cholesky, triangular solves, `index_add_`, gathers, RNG, `einsum`,
`where`) run natively on XPU — no CPU fallbacks observed
(`PYTORCH_DEBUG_XPU_FALLBACK=1` clean). `torch.profiler` XPU activity is
unavailable on this stack (pti-gpu collector error), so no kernel-level profile.

## Correctness

Small synthetic problem (24×24×12, K=16, 10 iters): shapes/dtypes correct,
all finite, final MSE comparable (reference float64 6.66e-05, CPU float32
7.05e-05, GPU float32 7.40e-05). First iteration carries one-time SYCL/JIT
warmup; steady-state iterations are fast.

## End-to-end results

Sampler-only seconds/iteration, float32, CPU = `bpfa_fast` with 1 BLAS thread.
GPU figures are steady-state iterations (excluding first-iteration warmup).

| preset | shape (P × N × K, nnz) | CPU s/iter | GPU s/iter | speedup |
| --- | --- | ---: | ---: | ---: |
| medium | 400 × 9,025 × 64, nnz≈345k | 1.19 | ~0.92 | ~1.3× |
| eds | 1,024 × 16,129 × 128, nnz≈1.62M | 12.2 | ~10.4 | ~1.2× |
| kv2 (synthetic) | 4,096 × 784,641 × 128, nnz≈111k | 22.6–26.5 | ~8–11 | ~2.3–2.7× |
| kv2 (real data) | 768×1024×1024 cube, 27,791 obs. voxels | 21.6 | ~7.6–8.0 | ~2.7× |

Final MSEs agree across backends within sampling noise; all outputs finite.

## Projected 2 kV full run (100 iterations)

| stage | old package | bpfa_fast (CPU) | GPU prototype |
| --- | ---: | ---: | ---: |
| Gibbs iterations | ~8,232 s | ~2,160 s | ~800 s |
| vectorise + reconstruct + I/O | ~61 s | ~60 s | ~60 s (fold still CPU) |
| **total** | **~2 h 18 m** | **~37 min** | **~15 min** |

## Interpretation / next steps

* The GPU win is real but **workload-dependent**: it is largest when `nband`
  is large (2 kV: 1024 channels), because the batched 1024×1024 Cholesky —
  45% of CPU iteration time — finally beats the CPU, and the N-length vector
  work accelerates well. For small `nband` (100–256) launch overhead and
  scatter contention eat most of the gain (~1.2–1.3×).
* The B390 is integrated and shares system memory bandwidth, so the
  bandwidth-bound residual/Z/S work gains less than the compute-bound
  factorisations.
* Natural follow-ups: fused residual-update kernels (fewer launches),
  segmented reduction for the CSC-ordered support instead of atomics,
  GPU reconstruction folding, and a `device=` switch in `bpfa_fast.bpfa`
  dispatching to this backend. None were attempted here; the prototype's
  purpose was feasibility, which is established.

## Integration

The backend is now integrated into the package as an optional device
(`bpfa_fast/gpu_sampler.py`, loaded lazily):

```python
bpfa_fast.bpfa_gp(X, Index, R, K, patch_size, n_iter, device="gpu")
bpfa_fast.bpfa(Y, mask, patch_size, device="gpu")   # sparse, float32 only
```

`device="cpu"` remains the default and is unchanged. `device="gpu"` raises for
`dtype=float64` and `method="dense"` (sparse float32 prototype scope; a fixed
dictionary `fixed_A` is supported with the `A` updates skipped), and raises an
informative `ImportError` when PyTorch/XPU is absent.

Verification (`check_gpu_equivalence.py`, GPU venv):

* Kernel level, identical inputs: posterior mean rel. err 1.8e-07, posterior
  draw rel. err 1.2e-07 (CPU vs XPU) — identical to float32 rounding.
* Sampler level, same seed: **not bitwise identical** (NumPy vs Torch RNG
  streams, S-step draw shapes, device scatter ordering; GPU↔GPU repeats differ
  by ~1e-7). Loss-trajectory correlation 0.9993, final MSEs 3.8e-05 (CPU) vs
  4.5e-05 (GPU) on the small test — statistically equivalent, consistent with
  the CPU float32 sampler's relationship to the reference.
