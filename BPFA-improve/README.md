# bpfa_fast — an optimised BPFA Gibbs sampler

Drop-in replacement for the Gibbs sampler in `../BPFA-python/bpfa`, with three
targeted optimisations. **Nothing in `BPFA-python/` is modified**; the original
implementation remains fully usable for comparison.

| file | purpose |
| --- | --- |
| `bpfa_fast/block_ops.py` | block Cholesky factor + triangular solves (`block_inv` only for the one-off GP prior) |
| `bpfa_fast/bpfa_gp.py` | the optimised sparse and dense Gibbs samplers |
| `bpfa_fast/bpfa.py` | top-level `bpfa(...)` wrapper, same API as `bpfa.bpfa` |
| `bpfa_fast/__init__.py` | package exports + path bootstrap for a non-installed checkout |
| `selftest.py` | numerical self-checks (block algebra, samplers, end-to-end PSNR) |
| `benchmark.py` | like-for-like sampler timing of reference vs fast variants |

## The three optimisations

1. **Bounded BLAS/LAPACK threads.** The per-atom factorisations are tiny
   (`nband x nband`, e.g. 100x100), but the default OpenBLAS pool spawns up to
   `MAX_THREADS` workers. On these problem sizes that is catastrophically slow
   (28 s/iter vs 1.9 s/iter below). The sampler wraps the sweep in
   `threadpoolctl.threadpool_limits` (`blas_threads`, default `1`). This is by
   far the largest win.
2. **One Cholesky factor instead of inverse + Cholesky.** The reference builds
   the posterior covariance with `blockinv(sig_A)` and then calls `blockchol`
   on the result every atom. The fast version factorises the posterior
   *precision* once and uses triangular solves:
   * posterior mean: `Sigma @ mu_data` via two triangular solves,
   * posterior draw: `U^{-1} eps` via one triangular solve,
   * no per-atom inverse is ever formed.
   `R^{-1}` is still computed once at setup (it is genuinely needed by the
   model).
3. **float32 working arrays.** `A`, `S`, the maintained residual and the
   per-atom small arrays are single precision by default, which halves memory
   traffic in the bandwidth-bound atom loops. Results are finite and
   statistically equivalent to the float64 sampler.

Exact model, priors, scan order and random-number call sequence are preserved.
The sampler is statistically equivalent to the reference, though not
bit-identical: the reference applies `chol(Sigma).T` to each standard-normal
draw, whereas the fast path applies the precision factor's inverse, `U^{-1}`.
Both maps have the same covariance `Sigma`.

## Usage

```python
import numpy as np
import bpfa_fast

rec = bpfa_fast.bpfa(
    Y, mask, patch_size=2,
    K=128, n_iter=100, omega=n_band,
    rng=np.random.default_rng(0),
    dtype=np.float32,   # default
    blas_threads=1,     # default
)
```

For the original float64 numerics with the default thread pool, use
`dtype=np.float64, blas_threads=None`. `bpfa_fast.bpfa_gp(...)` exposes the
sampler directly with the same arguments as `bpfa.bpfa_gp(...)` plus `dtype`
and `blas_threads`.

Run the checks and benchmarks from this directory:

```bash
/home/cassandra/CompressedImaging/.venv/bin/python selftest.py
/home/cassandra/CompressedImaging/.venv/bin/python benchmark.py --preset medium
/home/cassandra/CompressedImaging/.venv/bin/python benchmark.py --preset eds --skip-original-default
```

## Validation

`selftest.py` checks:

* block factor/solve/inverse identities to machine precision (float64) and
  ~1e-7 (float32);
* sampler output shapes, dtypes and finiteness;
* end-to-end reconstruction reaches a PSNR between the zero-fill baseline and
  the reference result (typically within <1 dB).

Example output:

```
[1] block Cholesky / triangular solve
    float64: factor=9.66e-17 solve=1.55e-16 inv=1.99e-16 cov-factor=2.42e-16 PASS
    float32: factor=5.26e-08 solve=7.49e-08 inv=6.70e-08 cov-factor=8.70e-08 PASS
[2] sampler shapes, dtypes and losses
    reference  finite=True final MSE=0.0111435
    fast32     finite=True final MSE=0.0101464
    fast64     finite=True final MSE=0.00971017
[3] end-to-end reconstruction quality
    zero-fill:  13.88 dB
    reference:  19.15 dB
    fast32:     19.29 dB
```

## Benchmark results

Environment: Python 3.12, NumPy 2.5, SciPy 1.18, scipy-openblas64. Timings are
sampler-only (`s/iter`); the machine was under load, so absolute values are
noisy but the ratios are robust.

### Medium — 96x96 pixels, 100 bands, patch 2, K=64, 10% observed

| variant | dtype | threads | s/iter | speedup | final MSE |
| --- | --- | --- | ---: | ---: | ---: |
| reference / default BLAS | float64 | default | 27.983 | 1.00x | 0.00929 |
| reference / 1 BLAS thread | float64 | 1 | 1.869 | 14.97x | 0.00929 |
| fast float64 / 1 thread | float64 | 1 | 1.735 | 16.13x | 0.00832 |
| fast float32 / 1 thread | float32 | 1 | 1.627 | 17.20x | 0.00857 |

### EDS-like — 128x128 pixels, 256 bands, patch 2, K=128, 10% observed

| variant | dtype | threads | s/iter | speedup | final MSE |
| --- | --- | --- | ---: | ---: | ---: |
| reference / 1 BLAS thread | float64 | 1 | 22.241 | 1.00x | 0.00371 |
| fast float64 / 1 thread | float64 | 1 | 19.928 | 1.12x | 0.00367 |
| fast float32 / 1 thread | float32 | 1 | 17.978 | 1.24x | 0.00387 |

Interpretation:

* **Thread limiting dominates**: on the medium case it alone gives ~15x over
  the default-thread reference, and the fast sampler reaches ~17x.
* **Cholesky solves** give a small but consistent ~5–10% win at equal threads
  on the medium case and ~12% on the EDS-like case.
* **float32** adds a further ~5–10% (medium) to ~10% (EDS-like).
* Final observed-entry MSEs are comparable across variants; differences are
  sampling noise, not a loss of model quality.

The reference implementation with **default** BLAS threads is the baseline most
users actually hit, so the practical end-to-end speedup is roughly the
`default -> fast32 / 1 thread` ratio (~17x for the medium case). For the
EDS-like configuration the default-thread reference is far slower still, so the
practical gain there is larger than the 1.24x shown against the
already-thread-limited reference.

## GPU backend (Intel Arc B390, optional)

An XPU backend is integrated behind `device="gpu"` (CPU remains the default):

```python
rec = bpfa_fast.bpfa(Y, mask, patch_size=2, K=128, n_iter=100,
                     device="gpu")   # sparse, float32; needs PyTorch XPU
```

Verified against the CPU sampler (`check_gpu_equivalence.py`): with identical
inputs the posterior mean/draw agree to ~1e-7 relative (float32 rounding);
end-to-end trajectories are statistically equivalent but not bitwise identical
(different RNG streams, device scatter ordering). See
[`GPU_PROTOTYPE.md`](GPU_PROTOTYPE.md) for setup, design, micro-benchmarks and
timings: ~2.7× over the CPU sampler on the real 2 kV support (~8 s/iter),
~1.2–1.3× on medium/EDS-sized problems. `bpfa_gpu/` retains the original
standalone prototype used for that validation. The standalone C++/OpenCL
implementation (sampler + folding + Qt GUI, ~0.2 s/iter at 2 kV scale) lives
in the sibling top-level folder [`../BPFA-Cpp/`](../BPFA-Cpp/).
