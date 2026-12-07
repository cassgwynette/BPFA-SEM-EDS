"""
Beta Process Factor Analysis (BPFA)
====================================
Python port of the BPFA algorithm for dictionary learning, denoising, and
inpainting of hyperspectral images.

Original MATLAB code by Zhengming Xing, Duke University (zx7@duke.edu) and
improved by Etienne Monier (https://github.com/etienne-monier).

This package is shared under the MIT License.
"""

from .block_ops import blockinv, blockchol
from .cov_matrix import cov_matrix
from .sparse_mult import sparse_mult
from .vectorize_patch import vectorize_patch
from .inpainting_output import inpainting_output, inpainting_output_from_patches
from .missing_band import missing_band
from .bpfa_gp import bpfa_gp
from .gp_predict import gp_predict
from .bpfa import bpfa

__all__ = [
    "blockinv",
    "blockchol",
    "cov_matrix",
    "sparse_mult",
    "vectorize_patch",
    "inpainting_output",
    "inpainting_output_from_patches",
    "missing_band",
    "bpfa_gp",
    "gp_predict",
    "bpfa",
]
