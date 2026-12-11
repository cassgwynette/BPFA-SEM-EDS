# bpfa_fast — an optimised BPFA Gibbs sampler

Drop-in replacement for the Gibbs sampler in `../BPFA-dep/bpfa`, with three
targeted optimisations. (The patch-vector ordering bugfix — spatial-major,
band-fastest, matching `cov_matrix` — was applied to both this package and
the duplicated `BPFA-dep/bpfa` copies.)

| file | purpose |
| --- | --- |
| `bpfa_fast/block_ops.py` | block Cholesky factor + triangular solves (`block_inv` only for the one-off GP prior) |
| `bpfa_fast/bpfa_gp.py` | the optimised sparse and dense Gibbs samplers |
| `bpfa_fast/bpfa.py` | top-level `bpfa(...)` wrapper, same API as `bpfa.bpfa` |
| `bpfa_fast/__init__.py` | package exports (self-contained; reference utilities vendored) |
| `bpfa_fast/gpu_sampler.py` | Intel XPU GPU sparse sampler (`device="gpu"`) |
| `OIread.py` | `.h5oina` → HyperSpy `.hspy` conversion (EDS cube + electron image) |
| `SEM-EDS.py` | `.hspy` SEM-EDS reconstruction driver (optional electron-trained dictionary) |
| `h5oina_reconstruct.py` | `.h5oina` → BPFA → element-map comparison figure pipeline |
| `2d_bpfa_comparison.py`, `generate_random_mask.py` | 2-D image masked-reconstruction comparison + random-mask utility |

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
    K=128, n_iter=100, omega=10.0,  # spectral GP length-scale in channels
    rng=np.random.default_rng(0),
    dtype=np.float32,   # default
    blas_threads=1,     # default
    # device="gpu",    # Intel XPU sampler (sparse, float32 only)
)
```

For the original float64 numerics with the default thread pool, use
`dtype=np.float64, blas_threads=None`. `bpfa_fast.bpfa_gp(...)` exposes the
sampler directly with the same arguments as `bpfa.bpfa_gp(...)` plus `dtype`,
`blas_threads`, `device`, and `fixed_A`.

Numerical self-checks for this sampler live in the repo-level
`experiments/selftest.py` (kept outside this package folder).
Benchmark/prototype scripts have been removed.

## GPU backend (Intel Arc B390, optional)

An XPU backend is integrated behind `device="gpu"` (CPU remains the default):

```python
rec = bpfa_fast.bpfa(Y, mask, patch_size=2, K=128, n_iter=100,
                     device="gpu")   # sparse, float32; needs PyTorch XPU
```

With identical inputs the posterior mean/draw agree with the CPU sampler to
~1e-7 relative (float32 rounding); end-to-end trajectories are statistically
equivalent but not bitwise identical (different RNG streams, device scatter
ordering). Install with `uv sync --extra gpu` from the repo root; the backend
lives in `bpfa_fast/gpu_sampler.py`. The standalone C++/OpenCL
implementation (sampler + folding + Qt GUI, ~0.2 s/iter at 2 kV scale) lives
in the sibling top-level folder [`../BPFA-Cpp/`](../BPFA-Cpp/).
