"""BPFA-EM: online (mini-batch) Beta Process Factor Analysis EM.

Implements the stochastic-EM BPFA algorithm of Sertoglu & Paisley
(EUSIPCO 2015) in the online formulation of Wells' thesis Ch. 3:
mini-batch sparse coding (selective E-step, Eq. 12) alternating
with ``rho_t``-blended dictionary and ``q(pi)`` updates
(Sertoglu Eq. 19-21).  Inputs: 2-D images (TIFF/PNG/...), NumPy
arrays/cubes, and Oxford Instruments ``.h5oina`` EDS files.
"""

from .elements import channel_windows, element_energy, parse_element_token
from .io import (
    EDSCube,
    h5oina_info,
    load_data,
    load_h5oina,
    load_h5oina_electron_image,
    load_image,
)
from .model import (
    BPFAEM,
    BPFAEMResult,
    SparseCodeResult,
    reconstruct,
    sparse_code_batch,
)
from .patches import PatchGrid, fold_patches, patch_origins, unwrap_batch
from .sparse_compare import (
    FractionResult,
    integrate_maps_from_cube,
    make_random_mask,
    psnr,
    run_sparse_sampling_sweep,
    ssim,
)

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("bpfa-em")
except PackageNotFoundError:  # not installed (source-tree import): fall back
    __version__ = "0.1.0"

__all__ = [
    "BPFAEM",
    "BPFAEMResult",
    "EDSCube",
    "FractionResult",
    "PatchGrid",
    "SparseCodeResult",
    "__version__",
    "channel_windows",
    "element_energy",
    "fold_patches",
    "h5oina_info",
    "integrate_maps_from_cube",
    "load_data",
    "load_h5oina",
    "load_h5oina_electron_image",
    "load_image",
    "make_random_mask",
    "parse_element_token",
    "patch_origins",
    "psnr",
    "reconstruct",
    "run_sparse_sampling_sweep",
    "sparse_code_batch",
    "ssim",
    "unwrap_batch",
]
