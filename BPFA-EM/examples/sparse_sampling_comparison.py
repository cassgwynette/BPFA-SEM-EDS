#!/usr/bin/env python
"""Sparse-sampling comparison with BPFA-EM (image or .h5oina EDS cube).

Runs BPFA-EM at the requested observed mask fractions — plain
fractions in (0, 1] via ``--fractions``/``--sparsities`` (e.g.
``--fractions 0.02 0.03 0.05`` runs 2%, 3% and 5% observed
pixels/voxels; default 0.02 0.05 0.10 0.20 0.30) — and
writes a figure comparing Original | Sparse sample | Reconstruction,
annotated with PSNR and SSIM.  For ``.h5oina`` files the cube is
reconstructed first and then integrated over the requested element
windows; the figure also shows the in-file electron image.

    # Any image (TIFF/PNG/JPEG/...)
    python examples/sparse_sampling_comparison.py photo.tiff \\
        --output figures/photo_sparse.png

    # Any image at explicit fractions (2%, 3% and 5% observed)
    python examples/sparse_sampling_comparison.py photo.tiff \\
        --fractions 0.02 0.03 0.05 --output figures/photo_sparse.png

    # EDS cube (quick cropped test)
    python examples/sparse_sampling_comparison.py "map.h5oina" \\
        --elements C O Si Al --crop 256 --output figures/map_sparse.png

This is a thin wrapper around ``bpfa_em.sparse_compare`` — the same
sweep is available as ``bpfa-em sparse-compare ...`` once the package
is installed (``pip install -e '.[images]'``).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bpfa_em.sparse_compare import main

if __name__ == "__main__":
    raise SystemExit(main())
