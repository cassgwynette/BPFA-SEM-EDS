# BPFA-EM

Online (mini-batch / stochastic EM) **Beta Process Factor Analysis**
dictionary learning for inpainting 2-D images and hyperspectral EDS
cubes. Pure NumPy/SciPy CPU implementation.

## Algorithm

Implements the BPFA-EM of Sertoglu & Paisley, *Scalable Bayesian
nonparametric dictionary learning* (EUSIPCO 2015), in the **online
dictionary-learning formulation** of Wells' thesis *Computational
Methods for Real-Time Subsampled STEM* (Univ. of Liverpool, 2024),
Ch. 3 (§3.1–3.2, Algorithm 6). Differences from the repository's
existing Gibbs-sampler BPFA (`BPFA-python/bpfa_fast`, `BPFA-dep`):
this is deterministic MAP-EM (no MCMC), the dictionary size is
learned through the beta-Bernoulli prior, and learning proceeds by
stochastic updates on mini-batches rather than full-batch sweeps.

Per mini-batch `C_t` (Sertoglu Eq. 17–21):

1. **Sparse coding** — selective E-step (Algorithm 1 / Eq. 12):
   greedily add the atom with the largest expected log-likelihood
   gain `ξ_j⁺ − ξ_j⁻ > 0`, recomputing the weight posterior
   `q(w_A)` after each addition (OMP-like).
2. **Dictionary** — batch MAP proposal `D′_t` (Eq. 19), then
   `D ← (1−ρ_t)D + ρ_t D′_t` (with optional column normalisation,
   thesis §3.2.4.2).
3. **`q(π_k)`** — SVI natural-gradient blend (Eq. 20–21).

with `ρ_t = (t0+t)^{-κ}` (defaults `t0=10, κ=0.75`).

Notes and deliberate generalisations (see `bpfa_em/model.py`
docstring for derivations):

- **Masked observations** (thesis Eq. 3.1 subsampling operator `Φ`):
  all inner products are over observed patch entries only; the
  dictionary proposal becomes row-wise. Fully observed patches
  reduce exactly to Sertoglu's equations.
- Precisions `γ_d, γ_w, γ_ε` are fixed by default (Sertoglu fixes
  `σ²` externally); `update_precisions=True` adds complete-data
  M-step estimates blended by `ρ_t`.
- Data are internally scaled by their observed RMS, so `sigma` and
  the precisions are dimensionless (in RMS units). The learned
  `dictionary_` is in scaled units; reconstructions are returned in
  the input's units.

## Install

```bash
cd BPFA-EM
pip install -e .            # core: numpy, scipy, h5py
pip install -e '.[images]'  # + Pillow, tifffile & matplotlib (images + figures)
pip install -e '.[dev]'     # + pytest
# or, into this repository's uv venv:
uv pip install -e '.[images]'
```

In this repository the root `.venv` can be used directly:
`../.venv/bin/python -m pytest tests/` from this directory.

## Usage

### Images (TIFF, PNG, JPEG, …) and arrays

```python
import numpy as np
from bpfa_em import BPFAEM, load_image, reconstruct

image = load_image("micrograph.tiff")          # (H, W) or (H, W, C)
rng = np.random.default_rng(0)
mask = rng.random(image.shape[:2]) < 0.25      # spatial mask, True = observed

result = reconstruct(image, mask, K=128, patch_size=8,
                     batch_size=512, n_epochs=2, seed=0)
rec = result.reconstruction                    # same shape/units as image
print(result.model.pi_mean_)                   # learned atom-use probabilities
```

### EDS cubes (`.h5oina`)

```python
from bpfa_em import load_h5oina, BPFAEM

# Only the C/O/Si/Al energy windows are read (the full 1024-channel
# cube is never materialised). Files with only Window Integral maps
# (no Spectrum dataset) load those maps as channels instead.
cube = load_h5oina("map.h5oina", elements=["C", "O", "Si", "Al"])
print(cube.shape, cube.energies_kev)

model = BPFAEM(K=128, patch_size=4, batch_size=512, n_epochs=2, seed=0)
result = model.fit_reconstruct(cube.data)      # mask=None: all counts observed
maps = cube.integrate_maps(["C", "O", "Si", "Al"])  # original element maps
```

To reconstruct a *subsampled* EDS acquisition, pass a mask, e.g.
`mask = rng.random(cube.data.shape[:2]) < 0.3` (same pixels in every
channel) or a full `(Y, X, E)` boolean mask. For already-sparse
cubes where only non-zero voxels were measured, pass
`mask=np.isfinite(data) & (data != 0)` explicitly — `mask=None`
treats zeros as measured values.

### Streaming / online use

```python
model = BPFAEM(K=64, patch_size=8, batch_size=256, seed=0)
for patches, patch_mask in incoming_batches():     # (B, n) arrays
    model.partial_fit(patches, patch_mask, n_total_patches=total)
codes = model.sparse_code(patches, patch_mask)     # no learning
```

### CLI

```bash
bpfa-em info map.h5oina
bpfa-em extract map.h5oina --elements C O Si Al --output cube.npz
bpfa-em reconstruct micrograph.tiff --mask-frac 0.25 \
    --patch-size 8 --K 128 --epochs 2 --batch-size 512 --output rec.npy
bpfa-em reconstruct map.h5oina --elements C O Si Al \
    --mask-frac 0.3 --output rec.npz
```

### Sparse-sampling comparison figure

`sparse-compare` (also `examples/sparse_sampling_comparison.py`) runs the
full sweep at 2%, 5%, 10%, 20% and 30% **observed** pixels — a fresh
BPFA-EM trained on each sparse sample alone — and writes a comparison
figure annotated with PSNR and SSIM (NumPy/SciPy implementations, no
scikit-image dependency), plus a summary JSON (`--save-arrays` also saves
the maps as `.npz`):

```bash
# Any image (TIFF/PNG/JPEG/...): rows = fractions,
# columns = Original | Sparse sample | Reconstruction
bpfa-em sparse-compare micrograph.tiff --output figures/micrograph_sparse.png

# EDS cube: reconstruct, integrate the element windows, and show
# Original / Sparse / Reconstruction per element and fraction,
# with the in-file electron image as a banner panel
bpfa-em sparse-compare "map.h5oina" --elements C O Si Al \
    --output figures/map_sparse.png
# quick test on a crop:
bpfa-em sparse-compare "map.h5oina" --elements C O Si Al --crop 256
```

Options: `--fractions` (observed fractions to use), `--mask-mode
spatial|spatial-independent|voxel` (default `spatial`: the same pixel
mask in every channel), `--elements`/`--half-width`/`--crop`/`--slice`
for `.h5oina`, `--patch-size/--step/--K/--epochs/--batch-size/--sigma/
--max-atoms/--seed` for BPFA-EM (defaults differ slightly for EDS cubes:
patch 4, step 2, sigma 0.5, max-atoms 12), `--no-electron-panel`.
Programmatic API: `bpfa_em.run_sparse_sampling_sweep`, `bpfa_em.psnr`,
`bpfa_em.ssim` (`bpfa_em/sparse_compare.py`).

## Parameters (thesis §3.1.2 names in brackets)

| Parameter | Default | Meaning |
|---|---|---|
| `K` | 128 | dictionary size (upper bound; beta process prunes) |
| `patch_size` [B⃗] | 8 | spatial patch `(ph, pw)`; spans all channels |
| `batch_size` [Nbatch] | 512 | patches per mini-batch `|C_t|` |
| `n_epochs` [Nepoch] | 2 | passes over all patches in `fit` |
| `alpha` [β] | 1.0 | beta-process concentration |
| `gamma` / `pi0` | 1.0 / γ/K | expected active atoms per patch / initial sparsity fraction |
| `sigma`, `gamma_w`, `gamma_d` | 0.1, 0.1, 1.0 | noise std / weight & dictionary precisions (scaled units) |
| `schedule`, `rho0`, `t0`, `kappa` | power, —, 10, 0.75 | `ρ_t` (or constant `rho0`) |
| `step` | 1 | patch-origin stride (≤ patch size) |
| `max_atoms` [L] | None | support-size cap |
| `sampling` | permutation | epoch batch order (or `random` with replacement) |
| `normalize_dictionary` | True | unit-norm columns after each update |

Wells' optimised reconstructions used e.g. `K≈56–75`, `B0=8–10`,
`Nbatch,DL=50–90`, `ρ0≈0.99`, `Nepoch=2`, `π0=0.02` (Table 3.1) on
serial Python; Sertoglu used `K=256`, `|C_t|=1000`, 300 iterations,
`t0=10`, `κ=0.75` on 8×8 patches. Tune `K`, patch size and
`batch_size` to the data (thesis §3.4).

## Tests & demo

```bash
python -m pytest tests/        # unit checks incl. a brute-force Eq. 12 test
python examples/demo.py        # synthetic image + cube inpainting demo
```

## Limitations

- CPU/NumPy only (no GPU backend); sparse coding loops over
  mini-batches in Python, so large images/cubes are slow — increase
  `step` or reduce `K`/epochs for quick tests, and use element
  windows rather than full EDS cubes.
- `.hspy` files are not read (convert via `BPFA-python/OIread.py`
  or extract `.npy` first); `.h5oina` Spectrum must be
  `(n_pixels, n_channels)`.
- Patches always span all channels (joint spectral-spatial model);
  there is no spectral GP prior (cf. `omega` in `bpfa_fast`).

## References

- Sertoglu & Paisley, *Scalable Bayesian nonparametric dictionary
  learning*, EUSIPCO 2015 (the `Scalable_Bayesian_...BPFA-EM.pdf`
  in the literature folder).
- Wells, *Computational Methods for Real-Time Subsampled STEM*,
  PhD thesis, Univ. of Liverpool, 2024, Ch. 3.
- Paisley & Carin, *Nonparametric factor analysis with beta process
  priors*, ICML 2009.
