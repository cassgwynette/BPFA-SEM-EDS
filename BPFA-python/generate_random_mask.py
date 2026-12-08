#!/usr/bin/env python
"""Generate a random boolean mask.

Sparsity is given as a fraction/percentage in [0, 1], where ``0.05`` means 5%
of entries are ``True`` (sampled/observed) and 95% are ``False``.

Example
-------
    python generate_random_mask.py --size 768 1024 1024 --sparsity 0.05 \
        --seed 0 --output mask.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def generate_random_mask(
    size: tuple[int, ...] | list[int],
    sparsity: float,
    *,
    seed: int | None = None,
    chunk_size: int = 1_048_576,
) -> np.ndarray:
    """Return a random boolean mask of the given size.

    Parameters
    ----------
    size:
        Mask shape, e.g. ``(X, Y, Z)`` or ``(Y, X, channels)``.
    sparsity:
        Fraction of entries that should be ``True`` (observed). ``0.05`` means
        5% ``True``. Must be in ``[0, 1]``.
    seed:
        Optional random seed for reproducibility.
    chunk_size:
        Number of entries generated per chunk. Chunking avoids allocating a
        full-size float random array for large masks.

    Returns
    -------
    np.ndarray
        Boolean array with shape ``tuple(size)``.
    """
    size = tuple(int(s) for s in size)
    if any(s < 0 for s in size):
        raise ValueError(f"size values must be non-negative, got {size}.")
    sparsity = float(sparsity)
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}.")

    rng = np.random.default_rng(seed)
    mask = np.empty(size, dtype=bool)
    flat = mask.ravel()

    for start in range(0, flat.size, chunk_size):
        end = min(start + chunk_size, flat.size)
        flat[start:end] = rng.random(end - start) < sparsity

    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size",
        nargs="+",
        type=int,
        required=True,
        metavar="N",
        help="Mask dimensions, e.g. --size X Y Z",
    )
    parser.add_argument(
        "--sparsity",
        type=float,
        required=True,
        help="Fraction of True entries in [0, 1] (0.05 = 5%%)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output .npy path. If omitted, only prints a summary.",
    )
    args = parser.parse_args()

    mask = generate_random_mask(args.size, args.sparsity, seed=args.seed)

    true_count = int(mask.sum())
    total = int(mask.size)
    fraction = true_count / total if total else 0.0
    print(f"size:      {tuple(int(s) for s in args.size)}")
    print(f"sparsity:  {args.sparsity}")
    print(f"true:      {true_count}")
    print(f"total:     {total}")
    print(f"fraction:  {fraction:.8g}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, mask)
        print(f"saved:     {args.output}")


if __name__ == "__main__":
    main()
