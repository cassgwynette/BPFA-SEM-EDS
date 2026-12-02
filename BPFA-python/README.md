# BPFA – Beta Process Factor Analysis (Python)

Python port of the BPFA algorithm for dictionary learning, denoising, and
inpainting of hyperspectral images.

**Original MATLAB code** by Zhengming Xing, Duke University (`zx7@duke.edu`)
and improved by Etienne Monier (<https://github.com/etienne-monier>).  
This port is shared under the **MIT License**.

---

## Algorithm summary

BPFA learns an over-complete dictionary *A* and sparse binary usage
indicators *Z* from overlapping patches of a (hyper)spectral image observed
through a random sampling mask.  A Gaussian Process prior on the spectral
axis of each dictionary atom encourages spectral smoothness, enabling
interpolation to unobserved (missing) bands.

The latent variables are inferred by blocked Gibbs sampling.

---

## Package layout

```
bpfa/
├── __init__.py          – public API exports
├── block_ops.py         – blockinv, blockchol     (← blockinv.m, blockchol.m)
├── cov_matrix.py        – cov_matrix              (← CovMatrix.m)
├── sparse_mult.py       – sparse_mult             (← sparse_mult.m)
├── vectorize_patch.py   – vectorize_patch         (← VectorizePatch.m)
├── inpainting_output.py – inpainting_output       (← InpaintingOutput.m)
├── missing_band.py      – missing_band            (← MissingBand.m)
├── bpfa_gp.py           – bpfa_gp (Gibbs sampler)(← BPFA_GP.m)
├── gp_predict.py        – gp_predict              (← GP_Predict.m)
└── bpfa.py              – bpfa (top-level API)    (← BPFA.m)
demo.py                  – end-to-end demo         (← Demo.m)
```

---

## Installation

```bash
# Install dependencies into the project virtual environment
pip install -r requirements.txt

# Optionally install the package in editable mode
pip install -e .
```

---

## Quick start

```python
import numpy as np
from bpfa import bpfa

# Load your hyperspectral image as a float64 array (n1, n2, n_band)
Y = ...
# Build a 2-D boolean sampling mask
mask = np.random.rand(Y.shape[0], Y.shape[1]) > 0.5

Yhat = bpfa(Y, mask, patch_size=4, n_iter=100, K=128)
```

See `demo.py` for a complete worked example with synthetic data.

---

## Function reference

| Python | MATLAB | Description |
|---|---|---|
| `bpfa(Y, mask, patch_size, ...)` | `BPFA.m` | Top-level reconstruction |
| `bpfa_gp(X, Index, R, K, patch_size, n_iter)` | `BPFA_GP.m` | Gibbs sampler |
| `cov_matrix(wavelength, omega, patch_size, miss_index)` | `CovMatrix.m` | GP covariance |
| `vectorize_patch(XX, mask, patch_size, step)` | `VectorizePatch.m` | Extract patch columns |
| `inpainting_output(image, patch_size, m, n, Itab, Jtab)` | `InpaintingOutput.m` | Fold patches to image |
| `missing_band(band_ratio, n_band, patch_size, X, Index)` | `MissingBand.m` | Withhold bands |
| `gp_predict(A, R, Ron, Rn, tao, patch_size, K)` | `GP_Predict.m` | Predict missing atoms |
| `blockinv(A, patch_size)` | `blockinv.m` | Block-diagonal inverse |
| `blockchol(A, patch_size)` | `blockchol.m` | Block-diagonal Cholesky |
| `sparse_mult(Y_flag, D, S)` | `sparse_mult.m` | Sparse `diag(D)@Y@diag(S)` |

---

## Notes on the port

- **Indexing**: all indices are 0-based.
- **Cholesky convention**: `np.linalg.cholesky` returns the *lower* factor
  *L*; it is transposed to match MATLAB's upper-factor convention.
- **Random API**: MATLAB's `betarnd` / `gamrnd` are replaced with
  `numpy.random.Generator.beta` / `.gamma`.  Pass a seeded `np.random.default_rng(seed)`
  to `bpfa_gp` / `bpfa` for reproducible runs.
- **Sparse matrices**: `Index` is a `scipy.sparse.csc_matrix`; arithmetic
  inside the Gibbs loop uses dense NumPy for clarity but preserves the
  sparse path in `sparse_mult`.
