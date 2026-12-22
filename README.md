# Compressed Imaging — BPFA-EM

The tracked code in this repository is **BPFA-EM** (`BPFA-EM/`, import
package `bpfa_em`, distribution `bpfa-em`): a pure NumPy/SciPy (CPU)
implementation of online (mini-batch / stochastic EM) **Beta Process
Factor Analysis** dictionary learning for inpainting 2-D images and
hyperspectral SEM-EDS cubes from subsampled/masked observations.

It implements Sertoglu & Paisley's BPFA-EM (EUSIPCO 2015) in the online
formulation of Wells' thesis *Computational Methods for Real-Time
Subsampled STEM* (Univ. of Liverpool, 2024), Ch. 3: selective-E-step
sparse coding (Eq. 12) alternating with `rho_t`-blended dictionary
(Eq. 19) and `q(pi)` (Eq. 20–21) updates on mini-batches. Unlike a
Gibbs sampler it is deterministic MAP-EM: there is no MCMC, dictionary
size is pruned by the beta-Bernoulli prior, and models can be trained
streaming, patch batch by patch batch, with `partial_fit`.

> **History.** Earlier iterations of this repo contained a Gibbs-sampler
> BPFA (`bpfa_fast`, CPU/Intel-GPU, formerly `BPFA-python/`), a reference
> port (`bpfa`, formerly `BPFA-dep/`), application drivers
> (`h5oina_reconstruct.py`, `SEM-EDS.py`, …) and experiment scripts.
> Those were removed from the tracked tree in commit `736864f`
> ("removed older BPFA package that could not run on very large files")
> and are **not** part of the current package — they remain available in
> git history before that commit (and may exist as untracked local
> working copies). Instructions in older figures/README revisions that
> reference them no longer apply to a fresh clone. The root
> `pyproject.toml`/`uv.lock` are likewise retained from that earlier
> workspace (HyperSpy / PyTorch-XPU environment for the removed GPU
> sampler) and double as the uv **workspace root** that includes
> `BPFA-EM/` as a member, so `uv sync` works from the repo root as
> well as inside `BPFA-EM/`; pip installs don't need them — see
> Installation below.

## Repository layout (tracked files)

| Path | Contents |
|---|---|
| `BPFA-EM/bpfa_em/model.py` | `BPFAEM` model: mini-batch sparse coding, dictionary/`q(pi)` updates, `fit` / `fit_reconstruct` / `reconstruct`, streaming `partial_fit` / `sparse_code` |
| `BPFA-EM/bpfa_em/patches.py` | Patch geometry (`PatchGrid`, origins, unwrap/fold) shared by images and cubes; patches always span all channels |
| `BPFA-EM/bpfa_em/io.py` | Readers: 2-D images (TIFF/PNG/JPEG/…, `.npy`/`.npz`) and Oxford `.h5oina` EDS files (spectrum windows or Window-Integral maps, electron image, header info) without materialising a full 1024-channel cube |
| `BPFA-EM/bpfa_em/elements.py` | Element line energies (Kα/Lα) and energy-window → channel mapping |
| `BPFA-EM/bpfa_em/sparse_compare.py` | Sparse-sampling sweep at several observed fractions: `run_sparse_sampling_sweep`, `make_random_mask`, `psnr`/`ssim`, Original/Sparse/Reconstruction figures |
| `BPFA-EM/bpfa_em/cli.py`, `__main__.py` | `bpfa-em` command line: `info`, `extract`, `reconstruct`, `sparse-compare` |
| `BPFA-EM/examples/` | `demo.py` (synthetic image + cube, no external data) and `sparse_sampling_comparison.py` (standalone wrapper for the sweep) |
| `BPFA-EM/tests/` | pytest suite, 83 tests (see Tests below); synthetic `.h5oina` writer included, no real data files needed |
| `BPFA-EM/pyproject.toml` | Package metadata: core deps `numpy`, `scipy`, `h5py`; extras `images` (Pillow, tifffile, matplotlib) and `dev` (pytest); `bpfa-em` entry point |
| `README.md` (this file) | The repository's only README: package documentation — algorithm, installation, usage, parameters, tests, limitations, references |
| `pyproject.toml`, `uv.lock`, `src/compressed_imaging/` | uv workspace root: legacy HyperSpy/PyTorch-XPU environment plus the `bpfa-em` workspace member from `BPFA-EM/` (the `src/compressed_imaging/` stub is a leftover `uv init` scaffold that must stay tracked so the root distribution builds; pip users don't need any of this) |

## Installation

Requires Python ≥ 3.10 (`uv sync` at the repo root uses ≥ 3.12).

### With uv (recommended)

This repository is a uv workspace: the root `pyproject.toml` declares
`BPFA-EM/` as a member and depends on it, so uv works from both the
repo root and inside `BPFA-EM/` (sharing the root `.venv`/`uv.lock`):

```bash
# Full environment, from the repo root: bpfa_em + the legacy
# HyperSpy/PyTorch-XPU deps + pytest (the root `dev` group).
uv sync
uv run bpfa-em --help
uv run python -c "from bpfa_em import BPFAEM; print('ok')"

# …or lightweight (bpfa-em only, plus extras), from BPFA-EM/ —
# this writes the workspace environment to ../.venv:
cd BPFA-EM
uv sync --extra images --extra dev
uv run bpfa-em --help
```

`uv sync` re-syncs the shared workspace environment to the subset you
asked for last (root sync = everything; member sync = member deps
only), so if the HyperSpy environment "disappears" after a member
sync, just re-run `uv sync` at the repo root.

The pip-style uv variant (own `.venv` inside `BPFA-EM/`, mirroring the
pip instructions below):

```bash
cd BPFA-EM
uv venv                          # uv pip needs an existing venv first
uv pip install -e '.[images,dev]'
.venv/bin/bpfa-em --help
```

> Note: `compressed_imaging` (in `src/`) is **not** this package — it
> is the leftover `uv init` stub of the legacy root project, kept only
> so the root distribution builds. Nothing in `bpfa_em` imports it.
> (It used to be untracked, which made `uv sync` at the repo root fail
> on fresh clones with "Expected a Python module at:
> src/compressed_imaging/__init__.py" — it is tracked now.)

### With pip

From the `BPFA-EM/` directory:

```bash
cd BPFA-EM
python -m pip install -e .            # core: numpy, scipy, h5py
python -m pip install -e '.[images]'  # + Pillow/tifffile (TIFF/PNG/JPEG) and matplotlib (figures)
python -m pip install -e '.[dev]'     # + pytest   (combine extras as '.[images,dev]')
bpfa-em --help
```

If this repository's root `.venv` (created by `uv sync` at the root,
with heavier deps such as HyperSpy) is available, it can be used
directly without reinstalling: `../.venv/bin/python -m pytest tests/`
from `BPFA-EM/`, and the example scripts run with that interpreter
(the test suite adds the package to `sys.path` itself;
`examples/sparse_sampling_comparison.py` does too).

## Algorithm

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

Notes and deliberate generalisations (see the `bpfa_em/model.py`
docstring for derivations):

- **Masked observations** (thesis Eq. 3.1 subsampling operator `Φ`):
  all inner products are over observed patch entries only; the
  dictionary proposal becomes row-wise. Fully observed patches
  reduce exactly to Sertoglu's equations.
- Precisions `γ_d, γ_w, γ_ε` are fixed by default (Sertoglu fixes
  `σ²` externally); `update_precisions=True` adds complete-data
  M-step estimates log-blended by `ρ_t`: `σ²` from the expected
  observed residual, `γ_w` from active weights only, and `γ_d` from
  the stored dictionary (frozen while dictionary columns are
  normalised, where it would be redundant).
- Data are internally scaled by their observed RMS, so `sigma` and
  the precisions are dimensionless (in RMS units). The learned
  `dictionary_` is in scaled units; reconstructions are returned in
  the input's units.

## Using the package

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

To reconstruct a subsampled acquisition pass a mask — a `(Y, X)` spatial
mask (same pixels in every channel) or a full `(Y, X, E)` boolean mask.
Note `mask=None` treats zeros as measured values; for already-sparse
cubes where only non-zero voxels were measured, pass
`mask=np.isfinite(data) & (data != 0)` explicitly. The in-file electron
image is available via `load_h5oina_electron_image(path)`.

### Streaming / online use

```python
model = BPFAEM(K=64, patch_size=8, batch_size=256, seed=0)
for patches, patch_mask in incoming_batches():     # (B, n) arrays
    model.partial_fit(patches, patch_mask, n_total_patches=total)
codes = model.sparse_code(patches, patch_mask)     # coding only, no learning
```

### CLI

```bash
bpfa-em info map.h5oina
bpfa-em extract map.h5oina --elements C O Si Al --output cube.npz
bpfa-em reconstruct micrograph.tiff --mask-frac 0.25 \
    --patch-size 8 --K 128 --epochs 2 --batch-size 512 --output rec.npy
bpfa-em reconstruct "map.h5oina" --elements C O Si Al \
    --mask-frac 0.3 --output rec.npz
```

### Sparse-sampling comparison figure

`sparse-compare` runs the full sweep at **2%, 5%, 10%, 20% and 30%
observed** pixels — a fresh BPFA-EM trained on each sparse sample alone —
and writes a PSNR/SSIM-annotated figure plus a summary JSON
(`--save-arrays` additionally saves the maps as `.npz`):

```bash
# Any image: rows = fractions, columns = Original | Sparse | Reconstruction
bpfa-em sparse-compare micrograph.tiff --output figures/micrograph_sparse.png

# EDS cube: electron-image banner, then per element Original and, per
# fraction, Sparse sample + Reconstruction window integrals with PSNR/SSIM
bpfa-em sparse-compare "map.h5oina" --elements C O Si Al \
    --output figures/map_sparse.png
bpfa-em sparse-compare "map.h5oina" --elements C O Si Al --crop 256   # quick test
```

Fractions here are *observed* fractions in (0, 1] (as with
`--mask-frac` and the programmatic `run_sparse_sampling_sweep(...)`:
`0.1` = 10% observed everywhere).
`--mask-mode spatial|spatial-independent|voxel` (default `spatial`),
`--fractions`/`--sparsities` (observed fractions in (0, 1]: e.g.
`--fractions 0.02 0.03 0.05` runs 2%, 3% and 5% observed; default
`0.02 0.05 0.10 0.20 0.30`),
`--elements/--half-width/--crop/--slice`, and the usual
BPFA-EM options (`--patch-size/--step/--K/--epochs/--batch-size/--sigma/
--max-atoms/--seed`) are available; EDS defaults differ (patch 4,
step 2, sigma 0.5, max-atoms 12). The same sweep is available
programmatically as `bpfa_em.run_sparse_sampling_sweep(...)` with
`bpfa_em.psnr` / `bpfa_em.ssim` / `bpfa_em.make_random_mask`, and as the
standalone script `BPFA-EM/examples/sparse_sampling_comparison.py`.

## Parameters (thesis §3.1.2 names in brackets)

| Parameter | Default | Meaning |
|---|---|---|
| `K` | 128 | dictionary size (upper bound; beta process prunes) |
| `patch_size` [B⃗] | 8 | spatial patch `(ph, pw)`; spans all channels |
| `batch_size` [Nbatch] | 512 | patches per mini-batch `\|C_t\|` |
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
`batch_size` to the data (thesis §3.4). Data are scaled internally by
their observed RMS, so `sigma`/precisions are in RMS units;
reconstructions are returned in the input's units.

## Tests and examples

The tracked test suite lives in `BPFA-EM/tests/` (83 tests). Run it with
the `dev` extra installed (the `images` extra too, for the figure/PNG/
TIFF tests; optional-dependency tests skip cleanly when Pillow/tifffile/
scikit-image are absent):

```bash
uv run pytest BPFA-EM/tests -q      # repo root, after `uv sync` (full env)
cd BPFA-EM && uv run pytest -q      # same workspace env, from BPFA-EM/

cd BPFA-EM
pip install -e '.[images,dev]'
python -m pytest tests/ -q          # full suite (83 passed)
python -m pytest tests/test_sparse_compare.py -q   # one file
python -m pytest tests/ -k ssim -q                 # subset by keyword
# or, with this repository's pre-existing root venv:
../.venv/bin/python -m pytest tests/ -q
```

| File | Tests | Covers |
|---|---|---|
| `test_patches.py` | 7 | Patch origins (incl. appended last origin, step ≤ patch), unwrap→fold round-trip, index/origin validation, grid/step validation, mask dtype/non-finite handling, origins-copy isolation |
| `test_sparse_coding.py` | 4 | Selective E-step vs brute-force Eq. 12 evaluation (first picks, batch vs single patch, empty patch/support cap), dictionary proposal vs Eq. 15 for full masks |
| `test_model.py` | 18 | Image/cube inpainting beats masked baseline, streaming `partial_fit`, constant schedule/`pi0`, precision updates (incl. known-truth recovery and `gamma_d` freezing under normalisation), parameter validation, supplied-dictionary/non-finite-mask coding, patch-geometry mutation, zero-epoch handling, NaN-mask equivalence in `fit`, first-batch scale with NaNs, empty-batch state safety, non-finite dictionary/Beta rejection, stored-total validation |
| `test_io.py` | 8 | `.npy`/`.npz` loading (incl. multi-channel cubes), multi-page TIFF page selection and `page` validation (incl. page/channel *type* validation), PNG and (16-bit) TIFF round-trips |
| `test_h5oina.py` | 19 | Synthetic `.h5oina` files: header info, element/channel extraction (incl. K+L line-family unions, centre energies, exact-edge channel windows), crop validation/clipping, slice lookup errors, Spectrum-required guard, electron image (incl. transposed 2-D storage), Window-Integral-only files (incl. duplicate K/L maps per element, empty-file guard, `None` channel-total metadata), empty-selection guards, bare-string element tokens, line-family validation, missing-calibration guard |
| `test_sparse_compare.py` | 18 | PSNR/SSIM (incl. cross-check vs scikit-image when available, `data_range` validation), exact spatial masks (incl. tiny-fraction minimum), sweep shapes/sparse samples, cube map integration, electron cropping, crop parsing and plain-fraction (`0.1` = 10%) `--fractions`, figure guards (incl. empty EDS elements), CLI figure+JSON for an image and for an EDS cube, `--half-width` applied to integration windows, distinct saved-array keys for close fractions |
| `test_cli.py` | 9 | top-level `--help`, `info`/`reconstruct` on an image (incl. `--crop` on images, rejection of EDS-only flags there, fail-fast parameter validation, patch-larger-than-image parser error, `.npy` metadata-drop warning), `extract` on an image and on a `.h5oina`, `--slice`/`--page` wrong-input rejection |

Examples (no external data needed):

```bash
python examples/demo.py                          # synthetic image + EDS-like cube; prints masked→reconstructed PSNR
python examples/sparse_sampling_comparison.py --help
```

There are no other tracked test suites: the former `BPFA-dep` tests and
`experiments/selftest.py` were removed together with the old sampler
packages (see History above).

## Limitations

- CPU/NumPy only (no GPU backend); sparse coding loops over mini-batches
  in Python, so large images/cubes are slow — increase `step` or reduce
  `K`/epochs for quick tests, and use element windows rather than full
  EDS cubes.
- `.hspy` files are not read (extract to `.npy` first, or use HyperSpy
  and pass the array/mask directly); `.h5oina` Spectrum must be
  `(n_pixels, n_channels)`.
- Patches always span all channels (joint spectral-spatial model); there
  is no spectral GP prior (cf. the `omega` option of the former
  Gibbs-sampler implementation).

## References

- Sertoglu & Paisley, *Scalable Bayesian nonparametric dictionary
  learning*, EUSIPCO 2015.
- Wells, *Computational Methods for Real-Time Subsampled STEM*, PhD
  thesis, Univ. of Liverpool, 2024, Ch. 3.
- Paisley & Carin, *Nonparametric factor analysis with beta process
  priors*, ICML 2009.
- Original MATLAB BPFA: <https://github.com/etienne-monier/BPFA>
