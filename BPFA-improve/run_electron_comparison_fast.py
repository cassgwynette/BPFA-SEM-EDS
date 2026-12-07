#!/usr/bin/env python
"""Run ``electron_bpfa_comparison.py`` with the BPFA-improve sampler.

The original comparison script is imported unchanged; only its module-level
``bpfa`` callable is replaced with :func:`bpfa_fast.bpfa`.  The figure title is
annotated with the package/version that produced it, and the default output
path is distinct from the reference run's so the two figures can be compared.

Usage (same options as the original script)::

    python BPFA-improve/run_electron_comparison_fast.py \
        --iter 20 --step 4 --K 64 --patch-size 8 --seed 0 \
        --output figures/electron_bpfa_mask_comparison_bpfa_improve.png
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "BPFA-improve"))

import bpfa_fast  # noqa: E402
import electron_bpfa_comparison as cmp  # noqa: E402

PACKAGE_LABEL = "BPFA-improve (float32, 1 BLAS thread)"
DEFAULT_OUTPUT = "figures/electron_bpfa_mask_comparison_bpfa_improve.png"

# Swap in the optimised sampler (same call signature as the reference).
cmp.bpfa = bpfa_fast.bpfa

_original_make_figure = cmp.make_comparison_figure


def _make_labeled_figure(image, results, output_path, *, title, dpi=180):
    """Wrap the figure builder so the package version is visible in the title."""
    return _original_make_figure(
        image,
        results,
        output_path,
        title=f"{title} | {PACKAGE_LABEL}",
        dpi=dpi,
    )


cmp.make_comparison_figure = _make_labeled_figure


def main() -> None:
    argv = list(sys.argv[1:])
    if "--output" not in argv:
        argv += ["--output", DEFAULT_OUTPUT]
    # Let the untouched original script parse and run exactly as usual.
    sys.argv = ["electron_bpfa_comparison.py", *argv]
    cmp.main()


if __name__ == "__main__":
    main()
