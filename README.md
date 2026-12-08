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
| `BPFA-python/` | **Current package.** Optimised sampler `bpfa_fast` (CPU + Intel XPU GPU), vendored reference utilities, benchmarks and self-tests. This is the package to use. |
| `BPFA-dep/` | Original reference Python port (package name `bpfa`), kept for comparison and regression tests. Deprecated — prefer `bpfa_fast`. |
| `BPFA-master/` | MATLAB originals (reference only). |
| `BPFA-Cpp/` | C++ / OpenCL experiment (separate driver scripts). |
| `src/compressed_imaging/` | Root project application package (declared in the root `pyproject.toml`). |
| `SEM-EDS.py`, `run_*.py`, `*_figures.py` | Application and experiment drivers (SEM-EDS reconstruction, electron-guided dictionary transfer, GPU pipelines, held-out ablations). |
| `figures/` | Example outputs from the experiments below. |
| `h5py/EmilysGarnet/` | Example SEM-EDS / electron-image `.hspy` data used in the experiments (local data; bring your own `.hspy` files or adjust paths). |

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

### SEM-EDS driver

```bash
# Basic reconstruction (mask inferred from non-zero entries)
.venv/bin/python SEM-EDS.py "path/to/input.hspy" \
    --output "path/to/input_bpfa.hspy" --overwrite

# Electron-guided: learn the spatial dictionary from the associated
# electron image, then reconstruct the EDS cube with it fixed
.venv/bin/python SEM-EDS.py "h5py/EmilysGarnet/... Map Data 2.hspy" \
    --electron-image "h5py/EmilysGarnet/... Map Data 2_electron.hspy" \
    --fast --patch-size 2 --K 128 --electron-iter 30 --eds-iter 20 \
    --output "h5py/EmilysGarnet/reconstruction/output_bpfa.hspy" --overwrite
```

(`--fast` selects the `bpfa_fast` CPU sampler in `SEM-EDS.py`; the
full GPU pipelines are the `run_*_gpu.py` drivers.)

### Helper scripts

```bash
# Random boolean mask (sparsity = fraction of True / observed entries)
.venv/bin/python generate_random_mask.py --size 768 1024 1024 \
    --sparsity 0.05 --seed 0 --output mask.npy

# Element-map comparison figure (original vs reconstruction, optional electron panel)
.venv/bin/python element_map_comparison.py ORIGINAL.hspy RECONSTRUCTION.hspy \
    --electron-image ELECTRON.hspy \
    --output figures/element_maps.png --gamma-original 0.35 --gamma-reconstruction 0.7
```

## Benchmarks and comparisons

```bash
# Numerical self-checks of the optimised sampler (block algebra, shapes, PSNR)
cd BPFA-python && ../.venv/bin/python selftest.py

# CPU sampler timing: reference vs fast variants
../.venv/bin/python benchmark.py --preset medium
../.venv/bin/python benchmark.py --preset eds --skip-original-default

# GPU vs CPU timing (needs `uv sync --extra gpu`)
../.venv/bin/python benchmark_gpu.py --preset kv2
../.venv/bin/python check_gpu_equivalence.py

# Electron image with random masks (2/5/10/20/30% observed -> comparison figure)
../.venv/bin/python run_electron_comparison_fast.py \
    --iter 20 --step 4 --K 64 --patch-size 8 --seed 0 \
    --output figures/electron_bpfa_mask_comparison_bpfa_improve.png
```

Ablation / convergence experiments (each writes CSV/JSON summaries):

```bash
# Patch-size ablation with fixed 20% voxel hold-out (patch 2 vs 4)
.venv/bin/python heldout_patch_ablation.py --patch-sizes 2 4

# Spectral GP length-scale sweep (one GPU process per omega, then combine)
for om in 1024 100 25 10 5; do
  /path/to/gpu-venv/bin/python run_eds10k_omega_sweep.py --omega $om
done
/path/to/gpu-venv/bin/python run_eds10k_omega_sweep.py --stage combine

# Convergence trace to 200 iterations for one element map, then plot
/path/to/gpu-venv/bin/python run_2kv_convergence.py --element C --max-iter 200
.venv/bin/python convergence_figure.py
```

GPU pipelines for the 10 kV / 2 kV cubes are staged in
`run_eds10k_gpu.py`, `run_2kv_cube_gpu.py`, `run_electron_gpu_recon.py`
(`--stage prep|train-electron|joint|fixed|combine` — run stages as
separate processes; see each script's docstring).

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
