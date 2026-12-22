"""Command line interface: ``bpfa-em {info,extract,reconstruct,sparse-compare}``.

Examples
--------
    bpfa-em info "map.h5oina"
    bpfa-em extract "map.h5oina" --elements C O Si Al --output cube.npz
    bpfa-em reconstruct image.tiff --mask-frac 0.25 --output rec.npy
    bpfa-em reconstruct "map.h5oina" --elements C O Si Al \\
        --mask-frac 0.3 --output rec.npz
    bpfa-em sparse-compare image.tiff --output figures/image_sparse.png
    bpfa-em sparse-compare "map.h5oina" --elements C O Si Al \\
        --crop 256 --output figures/map_sparse.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .io import h5oina_info, load_h5oina, load_image
from .model import BPFAEM
from .sparse_compare import _apply_crop, add_sparse_compare_args, crop_arg, psnr
from .sparse_compare import run as _sparse_compare_run


def _save_array(path: Path, arr: np.ndarray, extra: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if extra and suffix != ".npz":
        print(
            f"warning: extra arrays {sorted(extra)} are not saved to {path} "
            "(only .npz stores extra arrays)",
            file=sys.stderr,
        )
    if suffix == ".npy":
        np.save(path, arr)
    elif suffix == ".npz":
        payload = {"data": arr}
        if extra:
            payload.update(extra)
        np.savez(path, **payload)
    elif suffix in (".tif", ".tiff"):
        try:
            import tifffile
        except ImportError as exc:
            raise RuntimeError("tifffile is required to write .tiff (pip install 'bpfa-em[images]').") from exc
        tifffile.imwrite(path, arr)
    else:
        raise ValueError(
            f"unsupported output suffix {suffix!r}; use .npy, .npz or .tiff."
        )


# Shared with bpfa_em.sparse_compare (sparse-compare --crop).
_crop_arg = crop_arg


def _effective_half_width(parser, value):
    """Validate ``--half-width`` and resolve its default (0.05 keV)."""
    if value is not None and (not np.isfinite(value) or value <= 0):
        parser.error("--half-width must be positive and finite")
    return 0.05 if value is None else value


def _add_reconstruct_args(p: argparse.ArgumentParser):
    p.add_argument("input", help="image (TIFF/PNG/...) or .h5oina file")
    p.add_argument("--output", required=True, help="output .npy/.npz/.tiff path")
    p.add_argument("--elements", nargs="+", default=None,
                   help="EDS elements (h5oina only), e.g. C O Si Al or Fe:L")
    p.add_argument("--channels", nargs="+", type=int, default=None,
                   help="EDS spectrum channels to extract (h5oina only)")
    # default=None marks "not supplied" so --half-width can be
    # rejected on image input; effective default 0.05 resolved in main().
    p.add_argument("--half-width", type=float, default=None,
                   help="element window half-width in keV (h5oina only; default 0.05)")
    p.add_argument("--crop", type=_crop_arg, default=None,
                   help="int square crop, or y0,y1,x0,x1")
    p.add_argument("--mask-frac", type=float, default=None,
                   help="observed fraction for a random spatial mask, e.g. 0.25")
    p.add_argument("--patch-size", type=int, default=8)
    p.add_argument("--K", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2, dest="n_epochs")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--sigma", type=float, default=0.1,
                   help="noise std in data-RMS units (default 0.1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")


def _cmd_extract(args, parser, input_path: Path) -> int:
    half_width = _effective_half_width(parser, args.half_width)
    extra = {}
    if input_path.suffix.lower() == ".h5oina":
        cube = load_h5oina(
            input_path, elements=args.elements, channels=args.channels,
            half_width_kev=half_width, crop=args.crop,
        )
        arr = cube.data
        if cube.energies_kev is not None:
            extra["energies_kev"] = cube.energies_kev
        if cube.channel_indices is not None:
            extra["channel_indices"] = cube.channel_indices
        if cube.window_elements is not None:
            extra["window_elements"] = np.asarray(cube.window_elements)
        print(f"EDS cube {arr.shape} energies={extra.get('energies_kev')}")
    else:
        if args.elements or args.channels or args.half_width is not None:
            parser.error(
                "--elements/--channels/--half-width are only valid for .h5oina input"
            )
        arr = _apply_crop(load_image(input_path), args.crop)
        print(f"image {arr.shape}")
    _save_array(Path(args.output), arr, extra or None)
    print(f"saved {args.output}")
    return 0


def _cmd_reconstruct(args, parser, input_path: Path) -> int:
    t0 = time.perf_counter()
    half_width = _effective_half_width(parser, args.half_width)
    # Fail fast with parser errors (exit 2) instead of tracebacks
    # from BPFAEM/PatchGrid after loading (epochs=0 in particular
    # used to crash with a misleading "not initialised" RuntimeError;
    # the CLI cannot supply a dictionary, so >= 1 epoch is required).
    if args.n_epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.K < 1 or args.batch_size < 1:
        parser.error("--K and --batch-size must be >= 1")
    if args.patch_size < 1 or args.step < 1:
        parser.error("--patch-size and --step must be >= 1")
    if args.step > args.patch_size:
        parser.error("--step must be <= --patch-size (larger strides leave uncovered pixels)")
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("--sigma must be positive and finite")
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    if args.mask_frac is not None and not 0.0 < args.mask_frac <= 1.0:
        parser.error("--mask-frac must be in (0, 1]")
    if input_path.suffix.lower() == ".h5oina":
        cube = load_h5oina(
            input_path, elements=args.elements, channels=args.channels,
            half_width_kev=half_width, crop=args.crop,
        )
        data = cube.data
    else:
        if args.elements or args.channels or args.half_width is not None:
            parser.error(
                "--elements/--channels/--half-width are only valid for .h5oina input"
            )
        data = _apply_crop(load_image(input_path).astype(np.float64), args.crop)
        cube = None
    print(f"loaded {data.shape} from {input_path}", flush=True)

    mask = None
    if args.mask_frac is not None:
        rng = np.random.default_rng(
            np.random.SeedSequence(args.seed).spawn(1)[0]
        )
        mask = rng.random(data.shape[:2]) < args.mask_frac  # spatial, all channels
        print(f"spatial mask: {int(mask.sum())}/{mask.size} pixels observed", flush=True)

    model = BPFAEM(
        K=args.K, patch_size=args.patch_size, batch_size=args.batch_size,
        n_epochs=args.n_epochs, step=args.step, sigma=args.sigma,
        seed=args.seed, verbose=args.verbose,
    )
    result = model.fit_reconstruct(data, mask)
    rec = result.reconstruction
    print(
        f"trained {model.t_} batches in {time.perf_counter() - t0:.1f}s; "
        f"active atoms {int(np.count_nonzero(model.pi_mean_ > 1e-3))}/{model.K} "
        f"(pi_mean > 1e-3), mean atoms/patch last batch "
        f"{model.history_[-1]['mean_atoms_per_patch'] if model.history_ else float('nan'):.2f}",
        flush=True,
    )
    if mask is not None:
        data_range = float(np.ptp(data)) or 1.0
        print(f"PSNR vs original: full={psnr(data, rec, data_range):.2f} dB", flush=True)
    extra = {"dictionary": result.dictionary, "pi_mean": model.pi_mean_}
    if cube is not None and cube.energies_kev is not None:
        extra["energies_kev"] = cube.energies_kev
    _save_array(Path(args.output), rec.astype(np.float32), extra)
    print(f"saved {args.output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="bpfa-em",
        description="Online BPFA-EM dictionary learning / inpainting.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="summarise an image or .h5oina file")
    p_info.add_argument("input")

    p_extract = sub.add_parser("extract", help="extract a data cube/array to .npy/.npz")
    p_extract.add_argument("input")
    p_extract.add_argument("--output", required=True)
    p_extract.add_argument("--elements", nargs="+", default=None)
    p_extract.add_argument("--channels", nargs="+", type=int, default=None)
    p_extract.add_argument("--half-width", type=float, default=None,
                           help="element window half-width in keV (h5oina only; default 0.05)")
    p_extract.add_argument("--crop", type=_crop_arg, default=None,
                           help="int square crop, or y0,y1,x0,x1")

    p_rec = sub.add_parser("reconstruct", help="BPFA-EM reconstruct (inpaint) a file")
    _add_reconstruct_args(p_rec)

    p_sparse = sub.add_parser(
        "sparse-compare",
        help="sweep observed fractions (default 2/5/10/20/30%%), reconstruct each, "
             "and write an Original/Sparse/Reconstruction figure with PSNR+SSIM",
    )
    add_sparse_compare_args(p_sparse)

    args = parser.parse_args(argv)
    input_path = Path(args.input)

    if args.command == "info":
        if input_path.suffix.lower() == ".h5oina":
            print(json.dumps(h5oina_info(input_path), indent=2, default=str))
        else:
            arr = load_image(input_path)
            print(json.dumps({
                "file": str(input_path), "shape": tuple(arr.shape),
                "dtype": str(arr.dtype),
                "min": float(arr.min()), "max": float(arr.max()),
            }, indent=2))
        return 0

    if args.command == "extract":
        return _cmd_extract(args, parser, input_path)

    if args.command == "sparse-compare":
        return _sparse_compare_run(args, parser)

    return _cmd_reconstruct(args, parser, input_path)


if __name__ == "__main__":
    raise SystemExit(main())
