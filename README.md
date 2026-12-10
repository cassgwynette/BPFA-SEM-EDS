# Compressed Imaging — Python BPFA

This is a Python implementation of the MATLAB code in this repo:
<https://github.com/etienne-monier/BPFA>

It implements **Beta Process Factor Analysis (BPFA)** — a Bayesian
dictionary-learning model for reconstructing (hyper)spectral images from
incomplete observations — as a blocked Gibbs sampler, together with an
optimised implementation (`bpfa_fast`, CPU and Intel GPU) and SEM-EDS
application scripts built on top of it.

## Repository layout

| Path | Contents |
|---|---|
| `BPFA-python/` | **Current package.** Optimised sampler `bpfa_fast` (CPU + Intel XPU GPU), file readers (`OIread.py`, `SEM-EDS.py`) and reconstruction-comparison drivers (`h5oina_reconstruct.py`, `2d_bpfa_comparison.py`). This is the package to use. |
| `experiments/` | Non-core drivers kept out of the package folder: sampler self-checks (`selftest.py`), electron GPU reconstruction (`run_electron_gpu_recon.py`), fast-sampler wrapper (`run_electron_comparison_fast.py`), dwell-time sampling experiment (`dwell_time_sampling.py`), dense-cube spatial-mask investigation (`dense_spatial_mask.py`). |
| `BPFA-dep/` | Original reference Python port (package name `bpfa`), kept for comparison and regression tests. Deprecated — prefer `bpfa_fast`. |
| `BPFA-master/` | MATLAB originals (reference only). |
| `BPFA-Cpp/` | C++ / OpenCL experiment (separate driver scripts). |
| `src/compressed_imaging/` | Root project application package (declared in the root `pyproject.toml`). |
| `BPFA-python/h5oina_reconstruct.py`, `BPFA-python/SEM-EDS.py`, `BPFA-python/OIread.py` | Application drivers: end-to-end `.h5oina` → BPFA → element-map figure pipeline, `.hspy` SEM-EDS reconstruction, and `.h5oina` → `.hspy` conversion. |
| `BPFA-python/2d_bpfa_comparison.py` | General 2-D image masked-reconstruction comparison (any grayscale/colour image file). |
| `figures/` | Example outputs from the experiments below. |
| `h5py/EmilysGarnet/`, `h5oina/EmilysGarnet/` | Example SEM-EDS / electron-image data (converted `.hspy` files and raw `.h5oina` files) used in the experiments (local data; bring your own files or adjust paths). |

## Environment (reproduction)

Requirements: Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).
For GPU support you additionally need a compatible Intel GPU (XPU) with
current drivers — the GPU backend was verified on an Intel Arc B390.

```bash
git clone <this-repo> && cd CompressedImaging

# CPU environment (locked by the root pyproject.toml / uv.lock)
uv sync

# GPU support: adds the locked PyTorch XPU build (torch 2.9.1+xpu)
uv sync --extra gpu
```

Notes:

- `bpfa_fast` is **not** installed by the lockfile; scripts add
  `BPFA-python/` to `sys.path` (or set `PYTHONPATH=BPFA-python`).
  The deprecated reference package can be installed editable if needed:
  `uv pip install -e BPFA-dep` (plus `pytest` to run its tests).
- A plain `uv sync` (without `--extra gpu`) gives the CPU-only environment.

## Using the package

### Improved sampler (recommended)

```python
import sys
sys.path.insert(0, "BPFA-python")   # or set PYTHONPATH=BPFA-python

import numpy as np
import bpfa_fast

rec = bpfa_fast.bpfa(
    Y,                 # (n1, n2) image or (n1, n2, n_band) cube
    mask,              # None (infer finite & non-zero), (n1, n2), or (n1, n2, n_band)
    patch_size=2,
    n_iter=100,
    K=64,
    step=1,
    omega=10.0,        # spectral GP length-scale, in channels (see note below)
    rng=np.random.default_rng(0),
    device="gpu",      # "cpu" (default) or "gpu" (Intel XPU, sparse float32 only)
    return_losses=True,
)
```

Key arguments:

- `mask=None` treats finite, non-zero entries as observed — the right
  choice for already-sparse SEM-EDS cubes. A 2-D mask applies the same
  spatial pattern to all bands; a 3-D mask is per-voxel.
- `omega` is the GP spectral length-scale **in channel units**. The
  library default (1.0) is fine for single-band images. For EDS cubes,
  values around 5–25 channels (peak-width scale) decorrelate the element
  maps; the historic default `omega = n_band` (1024) over-smooths spectra
  and leaks signal across elements (see the ω sweep below).
- `learn_dictionary=False, dictionary_A=A` freezes a supplied dictionary
  and only infers codes/hyperparameters — this is how electron-trained
  dictionaries are transferred to EDS data. `return_dictionary=True`
  returns the learned `A`.
- The low-memory sparse path is the default: patch matrices are stored
  only on their observed support, so large cubes that previously needed
  >25 GB of dense `(P × N)` arrays now reconstruct in a few GB.

The same API is available at sampler level via `bpfa_fast.bpfa_gp(...)`,
which also accepts `fixed_A=...` and `device="gpu"`.

### Reference implementation (`BPFA-dep`, package `bpfa`)

```python
import sys
sys.path.insert(0, "BPFA-dep")
from bpfa import bpfa, bpfa_gp, vectorize_patch, inpainting_output

rec = bpfa(Y, mask, patch_size=2, n_iter=100, K=128,
           rng=np.random.default_rng(0), low_memory=True)
# bpfa_gp(..., method="dense" | "sparse")  — dense kept as reference
# vectorize_patch(..., sparse=True)        — support-only patch matrix
```

### `.h5oina` driver (recommended)

End-to-end pipeline: read a raw `.h5oina` file (EDS cube + electron image),
optionally subsample with a random mask, optionally train the dictionary
on the in-file electron image, reconstruct, integrate the selected
element peaks, and write an Original / Sparse sample / Reconstruction
comparison figure (plus `*_maps.npz` and `*_summary.json`):

```bash
# Electron-trained dictionary, 30% count mask, GPU
uv sync --extra gpu
.venv/bin/python BPFA-python/h5oina_reconstruct.py \
    "h5oina/EmilysGarnet/EmilysGarnet Emily's  Garnet 2kV  Map Data 2.h5oina" \
    --elements C O Si Al --train-electron --mask-frac 0.3 --device gpu

# Dictionary learned from the EDS cube itself, no mask, CPU
.venv/bin/python BPFA-python/h5oina_reconstruct.py \
    "h5oina/EmilysGarnet/EmilysGarnet Emily's  Garnet 10kv 3 Map Data 9.h5oina" \
    --elements C O Si Al --iter 20
```

Useful options: `--mask-mode spatial` (subsample pixels instead of nonzero
voxels; `spatial-independent` uses an independent pixel mask per channel),
`--omega` (spectral GP length-scale in channels, joint mode),
`--dict-max-patches` / `--patch-batch` (patch subset size for dictionary
learning / inference batch size in spatial joint mode — large masks run in
bounded memory via patch batching, channels are never split),
`--device gpu`, `--crop N` (top-left square crop for quick tests), and
`--output PATH` for the figure. Run with `--help` for the full list.

### SEM-EDS driver

```bash
# Basic reconstruction (mask inferred from non-zero entries)
.venv/bin/python BPFA-python/SEM-EDS.py "path/to/input.hspy" \
    --output "path/to/input_bpfa.hspy" --overwrite

# Electron-guided: learn the spatial dictionary from the associated
# electron image, then reconstruct the EDS cube with it fixed
.venv/bin/python BPFA-python/SEM-EDS.py "h5py/EmilysGarnet/... Map Data 2.hspy" \
    --electron-image "h5py/EmilysGarnet/... Map Data 2_electron.hspy" \
    --fast --patch-size 2 --K 128 --electron-iter 30 --eds-iter 20 \
    --output "h5py/EmilysGarnet/reconstruction/output_bpfa.hspy" --overwrite
```

(`--fast` selects the `bpfa_fast` CPU sampler in `SEM-EDS.py`; use
`h5oina_reconstruct.py --device gpu` for the GPU pipelines.)

### Helper scripts

```bash
# Random boolean mask (sparsity = fraction of True / observed entries)
.venv/bin/python BPFA-python/generate_random_mask.py --size 768 1024 1024 \
    --sparsity 0.05 --seed 0 --output mask.npy

```

## Comparisons and self-checks

```bash
# Numerical self-checks of the optimised sampler (block algebra, shapes, PSNR)
.venv/bin/python experiments/selftest.py

# Any 2-D grayscale/colour image (TIFF/PNG/JPEG/NPY/HSPY) with random masks
# (2/5/10/20/30% observed -> comparison figure)
.venv/bin/python BPFA-python/2d_bpfa_comparison.py \
    --input path/to/image.tiff --iter 20 --step 4 --K 64 --patch-size 8 --seed 0
# (the electron-image .hspy default input works unchanged; see --help)
```

Ablation / convergence experiments (each writes JSON summaries):

```bash
# Spectral GP length-scale sweep over the joint model (one run per omega)
for om in 1024 100 25 10 5; do
  .venv/bin/python BPFA-python/h5oina_reconstruct.py INPUT.h5oina \
      --elements C O Si Al --omega $om --output figures/omega_$om.png
done

# Dwell-time sampling (Poisson thinning of counts in every energy channel
# at several dwell fractions, rather than a spatial mask; add --window-only
# to restrict to the element windows), with BPFA reconstruction per fraction
# and per-panel PSNR vs the original maps in the figure
.venv/bin/python experiments/dwell_time_sampling.py INPUT.h5oina \
    --elements C O Si Al --dwell-fractions 0.02 0.05 0.10 0.20 0.30

# Convergence check: compare reconstructions at increasing iteration counts
# (training loss plateaus much later than held-out error; see figure below)
.venv/bin/python BPFA-python/h5oina_reconstruct.py INPUT.h5oina \
    --elements C O Si Al --iter 20 --output figures/iter20.png
.venv/bin/python BPFA-python/h5oina_reconstruct.py INPUT.h5oina \
    --elements C O Si Al --iter 100 --output figures/iter100.png
```

The Map Data 9 electron-image GPU reconstruction is staged in
`experiments/run_electron_gpu_recon.py`
(`--stage pure|train|fixed` — run stages as separate processes).

## Example figures

Full electron image (Map Data 9) reconstructed with `mask=None` on GPU —
the model acts as a strong denoiser; the dictionary-trained variant is
nearly identical:

![Electron image pure GPU reconstruction](figures/electron_10kV_MapData9_bpfa_improve_gpu_pure.png)

10 kV EDS element maps with the dictionary trained on the electron image
(per-channel reconstruction): uncorrelated maps, faithful element totals.

![EDS 10kV electron-dictionary reconstruction](figures/eds10k_MapData9_bpfa_gpu_electron_dict.png)

Same cube with the dictionary learned jointly from the EDS cube itself at
small spectral length-scale (ω = 10 channels): the cross-element leakage
seen at ω = 1024 is removed, though recovered signal is weak for these
sparse count data.

![EDS 10kV joint reconstruction omega 10](figures/eds10k_MapData9_bpfa_gpu_joint_eds_dict.png)

Convergence of the 2 kV element-map reconstructions (30 % mask): training
loss is still descending at iteration 20 (dashed), held-out error
effectively plateaus after ~75–100 iterations:

![Convergence traces](figures/2kV_elementmap_mask30_convergence.png)

## Notes and limitations

- Reconstructions are the **final Gibbs sample**, not a posterior mean or
  a loss minimiser; expect Monte Carlo variability between seeds/runs.
- The Gaussian likelihood is mismatched to Poisson count data: negative
  values can occur and isolated single counts are essentially
  unpredictable from neighbouring patches (see the held-out ablations).
- GPU backend: Intel XPU only, sparse float32; image folding stays on CPU.
- `BPFA-dep/` is deprecated and retained for comparison/tests; new work
  should use `BPFA-python/bpfa_fast`.
