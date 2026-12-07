# BPFA C++ / OpenCL implementation

Standalone C++ host program with OpenCL kernels implementing the sparse
BPFA Gibbs sampler and patch folding on an Intel Arc GPU (validated on the
Arc B390 via the NEO OpenCL 3.0 driver). It is independent of the Python
packages in `BPFA-improve/` (`bpfa_fast`, `bpfa_gpu`); a small Python driver
handles `.hspy`/`.npy` I/O around it.

## Build

```bash
make            # g++ + libOpenCL; OpenCL headers are vendored in include/CL/
```

## Run

Sampler-only modes (synthetic problems generated in-process):

```bash
./bpfa_opencl --small            # deterministic small problem; dumps problem.bin
./bpfa_opencl --bench            # 2 kV-scale synthetic (P=4096, N=784641, K=128)
./bpfa_opencl --bench --fold     # ... plus reconstruction folding
```

End-to-end driver (real data):

```bash
python run_opencl.py input.hspy --output reconstruction.hspy --iters 100 --K 128
python run_opencl.py cube.npy --output recon.npy --mask-ratio 0.1 --iters 20
```

The driver vectorises patches with the reference `bpfa.vectorize_patch`,
writes a binary problem dump, runs the binary (`--run in.bin out.bin`), and
saves the reconstruction (HyperSpy in → HyperSpy out, otherwise `.npy`).

## Design

- Device-resident state (A, S, Z, residual). Kernels for residual init,
  fused add-back+scatter, Z/S sampling with an in-kernel splitmix64 hash RNG.
- **A-step scatter is a deterministic segmented reduction**: the support is
  permuted by row once on the host and split into ≤64-entry segments, so
  real-data row skew (some bands have thousands of counts, most ~0) does not
  serialise the launch. Z/S column scatters use CAS-loop float atomics
  (contention ≈ nnz/N per bin).
- **A-step algebra on the host in float64**: the OU-kernel precision
  `exp(-|i-j|/omega)` is exactly tridiagonal, so each posterior block is a
  tridiagonal SPD system factored with O(nband) bidiagonal Cholesky
  recurrences — no dense inverses or Cholesky factorizations anywhere.
  The `tao` quadratic forms also use the tridiagonal precision (O(P·K)).
- Vectorised hyper reductions (per-atom-chunk `zsum`, float4 `ssum`).
- **Folding kernel** computes patch contributions (64-wide thread blocks,
  Z-sparsity skipped) directly into the image with float atomics, with a
  specialised full-block variant when `P % 32 == 0`, then divides by the
  per-pixel overlap counts. The image is streamed back in row slabs.

## Validation

Small deterministic problem (P=48, N=529, K=16) dumped to `problem.bin` and
run through the CPU `bpfa_fast` sampler on the identical instance: loss
trajectories track closely (final MSE 0.0773 OpenCL vs 0.0783 CPU) —
statistically equivalent, not bitwise (different RNG streams).

Synthetic structured cube (32×32×16, 20% observed, 20 iters): PSNR 19.0 dB
(OpenCL) vs 17.4 dB (CPU `bpfa_fast`) vs 14.8 dB zero-fill.

Real 2 kV EDS cube (768×1024×1024, 27,791 observed voxels): iteration 1
MSE 0.967 (CPU float32 sampler: 0.973), decreasing thereafter.

## Performance (Arc B390, this machine)

2 kV-scale synthetic sampler (P=4096, N=784,641, K=128, nnz≈111k):
**~0.19 s/iter** steady state (phases ≈ res 0.03, A 0.04, Z 0.04, S 0.04,
hyp 0.03 s). For comparison at the same scale: CPU `bpfa_fast` ≈22.6 s/iter,
Torch XPU GPU ≈8–11 s/iter, original package ≈82 s/iter average on the real
2 kV run.

Real 2 kV cube: ~0.21 s/iter steady state; folding kernel ~3 s
(fold+write dominated by 3.2 GB readback/write under memory pressure).

Projected full 100-iteration 2 kV reconstruction: ~20 s sampler + ~10 s
fold/write + patch vectorisation (~10 s) and file I/O — order **1 minute**
wall-clock end-to-end target hardware permitting, vs ~37 min for the CPU
package and ~2 h 18 min for the original run.

Note: timings on this shared machine vary with competing GPU load (a second
job sharing the B390 inflated bench iterations to ~2 s during validation).

## Limitations

- Column scatters (Z/S) use CAS float atomics: fast at low contention, but
  addition order is nondeterministic at rounding level. A fully segmented
  column reduction is possible future work.
- Sparse sampler only (no dense method, no `fixed_A`); float32 state with
  float64 A-step algebra.
- `.hspy` writing via HyperSpy needs multi-GB RAM headroom for large cubes
  (the driver frees the input cube before launching the binary; saving to
  `.npy` is the lighter path).
- First iteration includes driver JIT kernel compilation.
