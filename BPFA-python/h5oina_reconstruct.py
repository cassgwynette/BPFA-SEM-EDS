#!/usr/bin/env python
"""Reconstruct an .h5oina SEM-EDS cube with BPFA and compare element maps.

This is the consolidated driver for the experiments previously split across
many one-off scripts.  It reads a raw Oxford Instruments ``.h5oina`` file
directly (EDS spectrum cube, energy calibration and electron image all in
one file), runs BPFA on the EDS cube, integrates the result over the
selected X-ray line windows, and writes a comparison figure with rows

    Original  |  Sparse sample (only if a mask is used)  |  Reconstruction

and one column per requested element.

Options
-------
- Random mask: ``--mask-frac 0.3`` keeps 30% of the observed entries.
  ``--mask-mode count`` (default) subsamples nonzero voxels;
  ``--mask-mode spatial`` subsamples pixels (same 2D mask in every
  channel); ``--mask-mode spatial-independent`` subsamples pixels
  independently in every channel. Spatial joint reconstruction splits
  channels into budget-sized groups so arbitrary ratios run in bounded
  memory (per-group dictionaries).
- Dictionary: with ``--train-electron`` a spatial dictionary is learned
  from the electron image stored in the same file and held fixed while
  each selected energy channel is reconstructed independently.
  Without it, the dictionary is learned jointly from the EDS cube itself
  (``--omega`` is the spectral GP length-scale, in channels).
- ``--device gpu`` uses the BPFA-improve Intel XPU sampler
  (requires ``uv sync --extra gpu``); default is CPU.

Examples
--------
    # Electron-trained dictionary, 30% count mask, C/O/Si/Al maps
    uv sync --extra gpu
    .venv/bin/python BPFA-python/h5oina_reconstruct.py \
        "h5oina/EmilysGarnet/EmilysGarnet Emily's  Garnet 2kV  Map Data 2.h5oina" \
        --elements C O Si Al --train-electron --mask-frac 0.3 --device gpu

    # Dictionary learned from the EDS cube, no mask
    .venv/bin/python BPFA-python/h5oina_reconstruct.py \
        "h5oina/EmilysGarnet/EmilysGarnet Emily's  Garnet 10kv 3 Map Data 9.h5oina" \
        --elements C O Si Al --iter 20

Only the channels inside the selected element windows are reconstructed
(the full 1024-channel cube is not materialised); the run summary records
exactly which channels were used.  Outputs (figure, ``*_maps.npz`` and
``*_summary.json``) are written next to the figure path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, REPO_ROOT / "BPFA-dep"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import PowerNorm  # noqa: E402

import bpfa_fast  # noqa: E402
from bpfa_fast.cov_matrix import cov_matrix  # noqa: E402
from bpfa_fast.vectorize_patch import _patch_origins  # noqa: E402
import OIread  # noqa: E402
from generate_random_mask import generate_random_mask  # noqa: E402

# Hard budget for patch-entry support size. A spatial (per-pixel) mask on a
# many-channel cube expands to ratio * pixels * channels * patch overlaps
# entries, which quickly exceeds RAM; reject such runs up front with
# guidance instead of OOM-killing mid-sampling.
MAX_PATCH_ENTRIES = 100_000_000


def estimate_patch_entries(n_voxels, patch_size, step):
    """Approximate patch-entry count for a voxel support (upper bound)."""
    if n_voxels <= 0:
        return 0
    per_voxel = max(1.0, (float(patch_size) / float(max(step, 1))) ** 2)
    return int(n_voxels * per_voxel)


def channel_groups(counts_per_ch, patch_size, step):
    """Greedy channel groups whose patch-entry estimates fit the budget."""
    factor = max(1.0, (float(patch_size) / float(max(step, 1))) ** 2)
    groups = []
    cur = []
    cur_est = 0.0
    for c, nv in enumerate(counts_per_ch):
        e = float(nv) * factor
        if cur and cur_est + e > MAX_PATCH_ENTRIES:
            groups.append(cur)
            cur = []
            cur_est = 0.0
        cur.append(c)
        cur_est += e
    if cur:
        groups.append(cur)
    return groups


# ---------------------------------------------------------------------------
# Element / line energies (keV)
# ---------------------------------------------------------------------------

K_ALPHA_KEV = {
    "B": 0.183, "C": 0.277, "N": 0.392, "O": 0.525, "F": 0.677,
    "Na": 1.041, "Mg": 1.254, "Al": 1.487, "Si": 1.740, "P": 2.013,
    "S": 2.307, "Cl": 2.622, "K": 3.313, "Ca": 3.691, "Ti": 4.511,
    "V": 4.952, "Cr": 5.415, "Mn": 5.895, "Fe": 6.399, "Co": 6.930,
    "Ni": 7.478, "Cu": 8.048, "Zn": 8.639,
}
L_ALPHA_KEV = {
    "Ca": 0.341, "Ti": 0.452, "Cr": 0.573, "Mn": 0.637, "Fe": 0.705,
    "Co": 0.776, "Ni": 0.851, "Cu": 0.930, "Zn": 1.012,
}


def parse_element_token(token: str) -> tuple[str, str | None]:
    """Parse ``El``, ``El:K`` or ``El:L`` into (symbol, family-or-None)."""
    token = token.strip()
    family = None
    symbol = token
    for sep in (":", "-"):
        if sep in token:
            symbol, fam = token.split(sep, 1)
            family = fam.strip().upper()
            break
    symbol = symbol.strip().capitalize()
    if family is not None and family not in ("K", "L"):
        raise ValueError(f"Unknown line family in {token!r}; use K or L.")
    return symbol, family


def resolve_windows(h5file, slice_name, tokens, half_width_kev):
    """Return ({element: [channels]}, {element: (energy, family)}) for tokens."""
    _slice, eds_grp = OIread._find_eds_group(h5file, slice_name=slice_name)
    hdr = eds_grp["Header"]
    start_kev = float(OIread._scalar(hdr.get("Start Channel"), 0.0)) / 1000.0
    width_kev = float(OIread._scalar(hdr.get("Channel Width"), 10.0)) / 1000.0
    n_chan = int(OIread._scalar(hdr.get("Number Channels"), 0)) or None

    wi_grp = eds_grp["Data"].get("Window Integral")
    wi_lines = {}
    if isinstance(wi_grp, h5py.Group):
        for name, ds in wi_grp.items():
            sym = name.split()[0].capitalize()
            line = ds.attrs.get("X-ray Line")
            wi_lines[sym] = str(line) if line is not None else ""

    windows, meta = {}, {}
    for token in tokens:
        symbol, family = parse_element_token(token)
        if family is None:
            line = wi_lines.get(symbol, "")
            if line.startswith("Lα") and symbol in L_ALPHA_KEV:
                family = "L"
            else:
                family = "K"
        table = L_ALPHA_KEV if family == "L" else K_ALPHA_KEV
        if symbol not in table:
            raise ValueError(
                f"No {family}-line energy tabulated for element {symbol!r}. "
                f"Known Kα elements: {sorted(K_ALPHA_KEV)}; "
                f"Lα elements: {sorted(L_ALPHA_KEV)}."
            )
        energy = table[symbol]
        lo = int(np.floor((energy - half_width_kev - start_kev) / width_kev))
        hi = int(np.ceil((energy + half_width_kev - start_kev) / width_kev)) + 1
        lo = max(lo, 0)
        if n_chan:
            hi = min(hi, n_chan)
        if hi <= lo:
            raise ValueError(f"Empty energy window for {symbol} at {energy} keV.")
        windows[symbol] = list(range(lo, hi))
        meta[symbol] = (energy, family)
    return windows, meta, (start_kev, width_kev)


# ---------------------------------------------------------------------------
# Spectrum extraction (nonzero voxels in the selected channels only)
# ---------------------------------------------------------------------------

def extract_voxels(path, slice_name, subchannels, crop=None):
    """Scan the Spectrum dataset once; return nonzero voxels in subchannels.

    Returns dict with y, x, sub (index into subchannels), val arrays, the
    (possibly cropped) navigation shape, and the full shape.
    """
    ys_l, xs_l, ss_l, vs_l = [], [], [], []
    with h5py.File(path, "r") as f:
        resolved, eds_grp = OIread._find_eds_group(f, slice_name=slice_name)
        hdr = eds_grp["Header"]
        nx_full = int(OIread._scalar(hdr.get("X Cells"), 1))
        ny_full = int(OIread._scalar(hdr.get("Y Cells"), 1))
        spec_ds = OIread._find_spectral_dataset(
            eds_grp["Data"], n_pixels=nx_full * ny_full
        )
        n_pix = spec_ds.shape[0]
        cols = np.asarray(subchannels, dtype=int)
        block = 8192
        for s in range(0, n_pix, block):
            e = min(s + block, n_pix)
            chunk = np.asarray(spec_ds[s:e][:, cols])
            py, pc = np.nonzero(chunk)
            if py.size == 0:
                continue
            vals = chunk[py, pc].astype(np.int32)
            pix = py.astype(np.int64) + s
            yy = pix // nx_full
            xx = pix % nx_full
            if crop is not None:
                keep = (yy < crop[0]) & (xx < crop[1])
                yy, xx, pc, vals = yy[keep], xx[keep], pc[keep], vals[keep]
                if yy.size == 0:
                    continue
            ys_l.append(yy.astype(np.int32))
            xs_l.append(xx.astype(np.int32))
            ss_l.append(pc.astype(np.int32))
            vs_l.append(vals)
    y = np.concatenate(ys_l) if ys_l else np.empty(0, dtype=np.int32)
    x = np.concatenate(xs_l) if xs_l else np.empty(0, dtype=np.int32)
    sub = np.concatenate(ss_l) if ss_l else np.empty(0, dtype=np.int32)
    val = np.concatenate(vs_l) if vs_l else np.empty(0, dtype=np.int32)
    keep = val != 0
    shape = (crop[0], crop[1]) if crop else (ny_full, nx_full)
    return {
        "y": y[keep], "x": x[keep], "sub": sub[keep], "val": val[keep],
        "shape": shape, "full_shape": (ny_full, nx_full),
    }


def group_by_channel(vox, n_sub):
    """Order voxels by subchannel; return (arrays..., starts, keep_groups)."""
    order = np.argsort(vox["sub"], kind="stable")
    counts = np.bincount(vox["sub"], minlength=n_sub)
    starts = np.concatenate([[0], np.cumsum(counts)])
    return order, starts


def integrate_maps(y, x, sub, val, shape, elem_subindices):
    ny, nx = shape
    maps = {}
    flat = y.astype(np.int64) * nx + x.astype(np.int64)
    for name, subs in elem_subindices.items():
        sel = np.isin(sub, np.asarray(subs))
        m = np.bincount(flat[sel], weights=val[sel].astype(np.float64), minlength=ny * nx)
        maps[name] = m.reshape(ny, nx).astype(np.float32)
    return maps


# ---------------------------------------------------------------------------
# Patch helpers
# ---------------------------------------------------------------------------

def active_origins(ys, xs, n1, n2, ps, origins_y, origins_x):
    """Patch origins (indices into origins arrays) covering observed pixels."""
    oy_all = ys[:, None] - np.arange(ps)[None, :]
    ox_all = xs[:, None] - np.arange(ps)[None, :]
    # oy_all/ox_all: (n_obs, ps) offsets per axis; expand to both offsets.
    oy = np.broadcast_to(oy_all[:, :, None], (ys.size, ps, ps)).ravel()
    ox = np.broadcast_to(ox_all[:, None, :], (ys.size, ps, ps)).ravel()
    lut_y = -np.ones(n1, dtype=np.int64); lut_y[origins_y] = np.arange(origins_y.size)
    lut_x = -np.ones(n2, dtype=np.int64); lut_x[origins_x] = np.arange(origins_x.size)
    valid = (oy >= 0) & (oy < n1) & (ox >= 0) & (ox < n2)
    oi = lut_y[np.clip(oy, 0, n1 - 1)]
    oj = lut_x[np.clip(ox, 0, n2 - 1)]
    valid &= (oi >= 0) & (oj >= 0)
    codes = np.unique(oj[valid] * origins_y.size + oi[valid])
    return (codes % origins_y.size).astype(np.int64), (codes // origins_y.size).astype(np.int64)


def fold_patches(rec_patches, Oy, Ox, shape, ps):
    """rec_patches[s, patch] -> image-sized mean over covering active patches."""
    n1, n2 = shape
    P_s = ps * ps
    di_arr = np.arange(P_s) % ps
    dj_arr = np.arange(P_s) // ps
    Oy_vals = Oy  # origin coordinates (not indices) when step==1 arrays passed in
    acc = np.zeros(n1 * n2, dtype=np.float64)
    cnt = np.zeros(n1 * n2, dtype=np.int64)
    for s in range(P_s):
        idx = (Oy_vals + di_arr[s]) * n2 + (Ox + dj_arr[s])
        acc += np.bincount(idx, weights=np.asarray(rec_patches[s], dtype=np.float64), minlength=n1 * n2)
        cnt += np.bincount(idx, minlength=n1 * n2)
    out = np.zeros(n1 * n2, dtype=np.float32)
    nz = cnt > 0
    out[nz] = (acc[nz] / cnt[nz]).astype(np.float32)
    return out.reshape(n1, n2)


# ---------------------------------------------------------------------------
# Electron dictionary
# ---------------------------------------------------------------------------

def load_electron_binned(path, slice_name, target_shape):
    signal = OIread.load_h5oina_electron_image(path, slice_name=slice_name)
    if signal is None:
        raise ValueError("No electron image found in the .h5oina file; "
                         "rerun without --train-electron.")
    e = np.asarray(signal.data)
    del signal
    if e.shape == tuple(target_shape):
        return e.astype(np.float32)
    if e.shape[0] % target_shape[0] == 0 and e.shape[1] % target_shape[1] == 0:
        fy, fx = e.shape[0] // target_shape[0], e.shape[1] // target_shape[1]
        h, w = target_shape
        return e[:h * fy, :w * fx].reshape(h, fy, w, fx).mean(axis=(1, 3)).astype(np.float32)
    return np.asarray(OIread._resize_to(e, tuple(target_shape)), dtype=np.float32)


def train_electron_dictionary(path, slice_name, target_shape, *, patch_size, K,
                              n_iter, step, seed, device):
    electron = load_electron_binned(path, slice_name, target_shape)
    escale = float(np.std(electron))
    if not np.isfinite(escale) or escale == 0:
        escale = 1.0
    electron_norm = (electron / escale).astype(np.float32)
    print(f"Training electron dictionary: shape={electron_norm.shape} scale={escale:.6g} "
          f"patch={patch_size} K={K} step={step} iter={n_iter} device={device}", flush=True)
    t0 = time.perf_counter()
    _rec, losses, A_e = bpfa_fast.bpfa(
        electron_norm, None, patch_size=patch_size, n_iter=n_iter, K=K, step=step,
        omega=1.0, rng=np.random.default_rng(seed), return_losses=True,
        learn_dictionary=True, return_dictionary=True, device=device, verbose=True,
    )
    elapsed = time.perf_counter() - t0
    del _rec, electron, electron_norm
    return np.asarray(A_e), float(elapsed), [float(v) for v in losses], escale


# ---------------------------------------------------------------------------
# Reconstruction: electron dictionary, per channel
# ---------------------------------------------------------------------------

def reconstruct_per_channel(vox, shape, subchannels, elem_subindices, A_e,
                            *, patch_size, n_iter, step, device, seed,
                            obs_by_channel):
    """obs_by_channel: dict sub_idx -> (ys, xs) observed positions."""
    ny, nx = shape
    ps = patch_size
    P_s = ps * ps
    origins_y = _patch_origins(ny, ps, step)
    origins_x = _patch_origins(nx, ps, step)
    R1, _r, _rn = cov_matrix(np.array([1.0]), 1.0, ps, np.zeros(P_s, dtype=bool))

    order, starts = group_by_channel(vox, len(subchannels))
    y_s, x_s, v_s = vox["y"][order], vox["x"][order], vox["val"][order]

    elem_maps = {name: np.zeros((ny, nx), dtype=np.float32) for name in elem_subindices}
    sub_to_elem = {}
    for name, subs in elem_subindices.items():
        for s_idx in subs:
            sub_to_elem[s_idx] = name

    di_arr = np.arange(P_s) % ps
    dj_arr = np.arange(P_s) // ps
    w_num, w_den = 0.0, 0
    t0 = time.perf_counter()
    for c in range(len(subchannels)):
        lo, hi = int(starts[c]), int(starts[c + 1])
        ys_nz, xs_nz, vs_nz = y_s[lo:hi], x_s[lo:hi], v_s[lo:hi]
        obs_y, obs_x = obs_by_channel[c]
        if obs_y.size == 0:
            continue
        band = np.zeros((ny, nx), dtype=np.int32)
        if ys_nz.size:
            band[ys_nz, xs_nz] = vs_nz
        oi, oj = active_origins(obs_y, obs_x, ny, nx, ps, origins_y, origins_x)
        Oy, Ox = origins_y[oi], origins_x[oj]
        yy = Oy[:, None] + di_arr[None, :]
        xx = Ox[:, None] + dj_arr[None, :]
        obs_band = np.zeros((ny, nx), dtype=bool)
        obs_band[obs_y, obs_x] = True
        gathered = band[yy, xx]
        obs = obs_band[yy, xx]
        p_idx, s_idx = np.nonzero(obs)
        Xsp = sp.coo_matrix(
            (gathered[obs].astype(np.float64), (s_idx, p_idx)), shape=(P_s, oi.size)
        ).tocsc()
        Isp = sp.coo_matrix(
            (np.ones(p_idx.size, dtype=bool), (s_idx, p_idx)), shape=(P_s, oi.size)
        ).tocsc()
        _A, S_mat, Z_mat, _tao, losses = bpfa_fast.bpfa_gp(
            Xsp, Isp, R1, int(A_e.shape[1]), ps, n_iter,
            rng=np.random.default_rng(seed + 1000 * c), method="sparse",
            device=device, verbose=False, fixed_A=A_e,
        )
        rec_patches = (np.asarray(_A) @ (np.asarray(Z_mat) * np.asarray(S_mat)).T).astype(np.float32)
        rec_band = fold_patches(rec_patches, Oy, Ox, shape, ps)
        if c in sub_to_elem:
            elem_maps[sub_to_elem[c]] += rec_band
        w_num += float(losses[-1]) * int(p_idx.size)
        w_den += int(p_idx.size)
        print(f"  channel {subchannels[c]} done (active patches {oi.size}, "
              f"final MSE {float(losses[-1]):.6g})", flush=True)
    elapsed = time.perf_counter() - t0
    info = {"weighted_final_mse": (w_num / w_den if w_den else 0.0),
            "reconstruction_time_s": elapsed}
    return elem_maps, info


# ---------------------------------------------------------------------------
# Reconstruction: joint (dictionary learned from the EDS subcube)
# ---------------------------------------------------------------------------

def build_spatial_support(vox, shape, n_sub, mask):
    """Voxel support for a spatial mask over the selected subchannels.

    ``mask`` is either 2D ``(ny, nx)`` (same pixels in every subchannel)
    or 3D ``(ny, nx, n_sub)`` (independent mask per subchannel). Every
    masked voxel contributes one entry (values from the nonzero-voxel
    list, zero where no count was recorded). Avoids materialising a
    dense subcube; callers must budget-check the size with
    :func:`estimate_patch_entries` first.
    """
    ny, nx = shape
    mask = np.asarray(mask)
    if mask.ndim == 3:
        ys64, xs64, ss64 = np.nonzero(mask)
        if ys64.size == 0:
            z = np.empty(0, dtype=np.int32)
            return z, z.copy(), z.copy(), np.empty(0, dtype=np.float32)
        ys = ys64.astype(np.int32); xs = xs64.astype(np.int32); ss = ss64.astype(np.int32)
        vs = np.zeros(ys64.size, dtype=np.float32)
        vy, vx, vsub, vval = vox["y"], vox["x"], vox["sub"], vox["val"]
        if vy.size:
            keep = mask[vy, vx, vsub]
            if np.any(keep):
                sup_keys = (ys64.astype(np.int64) * nx + xs64) * n_sub + ss64
                vox_keys = (vy[keep].astype(np.int64) * nx + vx[keep]) * n_sub + vsub[keep]
                pos = np.searchsorted(sup_keys, vox_keys)
                vs[pos] = vval[keep].astype(np.float32)
        return ys, xs, ss, vs
    mask2d = mask
    my, mx = np.nonzero(mask2d)
    m = my.size
    if m == 0:
        z = np.empty(0, dtype=np.int32)
        return z, z.copy(), z.copy(), np.empty(0, dtype=np.float32)
    ys = np.repeat(my.astype(np.int32), n_sub)
    xs = np.repeat(mx.astype(np.int32), n_sub)
    ss = np.tile(np.arange(n_sub, dtype=np.int32), m)
    vs = np.zeros(m * n_sub, dtype=np.float32)
    vy, vx, vsub, vval = vox["y"], vox["x"], vox["sub"], vox["val"]
    if vy.size:
        keep = mask2d[vy, vx]
        if np.any(keep):
            pix_keys = my.astype(np.int64) * nx + mx.astype(np.int64)
            pos = np.searchsorted(pix_keys, vy[keep].astype(np.int64) * nx + vx[keep])
            vs[pos.astype(np.int64) * n_sub + vsub[keep]] = vval[keep].astype(np.float32)
    return ys, xs, ss, vs


def reconstruct_joint(vox, shape, subchannels, elem_subindices, *,
                      patch_size, n_iter, K, step, omega, device, seed,
                      support):
    """support: (ys, xs, sub_idx, vals) observed entries to fit."""
    ny, nx = shape
    ps = patch_size
    P_s = ps * ps
    n_sub = len(subchannels)
    origins_y = _patch_origins(ny, ps, step)
    origins_x = _patch_origins(nx, ps, step)
    Ni, Nj = origins_y.size, origins_x.size
    ys, xs, ss, vs = support
    est_entries = estimate_patch_entries(len(vs), patch_size, step)
    if est_entries > MAX_PATCH_ENTRIES:
        raise ValueError(
            f"support would expand to ~{est_entries:,} patch entries "
            f"(budget {MAX_PATCH_ENTRIES:,}); use --mask-mode count, "
            f"--train-electron, a larger --step, --crop, or fewer --elements"
        )
    lut_y = -np.ones(ny, dtype=np.int64); lut_y[origins_y] = np.arange(Ni)
    lut_x = -np.ones(nx, dtype=np.int64); lut_x[origins_x] = np.arange(Nj)

    rows_l, cols_l, vals_l = [], [], []
    for dj in range(ps):
        for di in range(ps):
            oy = ys.astype(np.int64) - di
            ox = xs.astype(np.int64) - dj
            valid = (oy >= 0) & (oy < ny) & (ox >= 0) & (ox < nx)
            oi = lut_y[np.clip(oy, 0, ny - 1)]
            oj = lut_x[np.clip(ox, 0, nx - 1)]
            valid &= (oi >= 0) & (oj >= 0)
            if not np.any(valid):
                continue
            s_idx = dj * ps + di
            rows_l.append((ss[valid].astype(np.int64) * P_s + s_idx).astype(np.int32))
            cols_l.append((oj[valid] * Ni + oi[valid]).astype(np.int32))
            vals_l.append(vs[valid].astype(np.float32))
    if not rows_l:
        # No observed entries fall in any sampled patch (e.g. an empty crop).
        elem_maps = {name: np.zeros(shape, dtype=np.float32) for name in elem_subindices}
        info = {"sampler_time_s": 0.0, "folding_time_s": 0.0,
                "reconstruction_time_s": 0.0, "losses": [],
                "final_mse": float("nan"), "empty_support": True}
        print("WARNING: empty observed support; returning zero maps.", flush=True)
        return elem_maps, info
    rows = np.concatenate(rows_l); cols = np.concatenate(cols_l); vals = np.concatenate(vals_l)
    P = P_s * n_sub
    N = Ni * Nj
    X = sp.coo_matrix((vals, (rows, cols)), shape=(P, N)).tocsc()
    Index = sp.coo_matrix(
        (np.ones(rows.size, dtype=bool), (rows, cols)), shape=(P, N)
    ).tocsc()
    del rows, cols, vals, rows_l, cols_l, vals_l
    print(f"Joint patch matrix: P={P} N={N} nnz={X.nnz} omega={omega:g}", flush=True)

    R, _ron, _rn = cov_matrix(
        np.arange(1, n_sub + 1, dtype=float), float(omega), ps, np.zeros(P, dtype=bool)
    )
    t0 = time.perf_counter()
    A, S, Z, _tao, losses = bpfa_fast.bpfa_gp(
        X, Index, R, K, ps, n_iter, rng=np.random.default_rng(seed),
        method="sparse", device=device, verbose=True, fixed_A=None,
    )
    t_sampler = time.perf_counter() - t0
    del X, Index, R

    # Fold only the selected window channels into element maps.
    t0 = time.perf_counter()
    ZS_T = np.ascontiguousarray((np.asarray(S) * np.asarray(Z)).T)
    del S, Z
    col_idx = np.arange(N, dtype=np.int64)
    Oy = origins_y[col_idx % Ni]
    Ox = origins_x[col_idx // Ni]
    del col_idx
    offsets = [(di, dj) for dj in range(ps) for di in range(ps)]
    count_flat = np.zeros(ny * nx, dtype=np.int64)
    for di, dj in offsets:
        count_flat += np.bincount((Oy + di) * nx + (Ox + dj), minlength=ny * nx)
    elem_maps = {}
    for name, subs in elem_subindices.items():
        acc = np.zeros(ny * nx, dtype=np.float64)
        for c in subs:
            patch_rec = np.asarray(A)[c * P_s:(c + 1) * P_s] @ ZS_T
            for s, (di, dj) in enumerate(offsets):
                acc += np.bincount(
                    (Oy + di) * nx + (Ox + dj),
                    weights=np.asarray(patch_rec[s], dtype=np.float64), minlength=ny * nx,
                )
            del patch_rec
        m = np.zeros(ny * nx, dtype=np.float32)
        nz = count_flat > 0
        m[nz] = (acc[nz] / count_flat[nz]).astype(np.float32)
        elem_maps[name] = m.reshape(ny, nx)
    t_fold = time.perf_counter() - t0
    info = {"sampler_time_s": t_sampler, "folding_time_s": t_fold,
            "reconstruction_time_s": t_sampler + t_fold,
            "losses": [float(v) for v in losses], "final_mse": float(losses[-1])}
    return elem_maps, info


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _robust_vmax(data, q):
    vals = data[np.isfinite(data)]
    vals = vals[vals > 0]
    if vals.size:
        return float(np.percentile(vals, q))
    hi = float(np.nanmax(data)) if np.isfinite(data).any() else 0.0
    return hi if hi > 0 else 1.0


def make_figure(orig_maps, sparse_maps, rec_maps, elem_meta, title, output_path, dpi=200):
    elements = list(orig_maps)
    rows = [("Original", orig_maps, 0.35, 99.9)]
    if sparse_maps is not None:
        rows.append(("Sparse sample", sparse_maps, 0.5, 99.9))
    rows.append(("BPFA reconstruction", rec_maps, 0.7, 99.5))
    n_rows = len(rows)
    fig, axes = plt.subplots(
        n_rows, len(elements),
        figsize=(4.2 * len(elements), 3.4 * n_rows + 1.2),
        constrained_layout=True, squeeze=False,
    )
    for col, name in enumerate(elements):
        energy, family = elem_meta[name]
        for row, (label, maps, gamma, q) in enumerate(rows):
            data = maps[name]
            vmax = _robust_vmax(data, q=q)
            norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
            ax = axes[row, col]
            im = ax.imshow(data, cmap="inferno", norm=norm, origin="upper",
                           interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{name} {family}α ({energy:.3f} keV)\n{label}", fontsize=11)
            cbar = fig.colorbar(im, ax=ax, location="bottom", fraction=0.046, pad=0.03)
            cbar.set_label("integrated counts (AU)", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output_path}", flush=True)
    return output_path


def fmt_time(seconds):
    seconds = float(seconds)
    return f"{seconds:.1f} s ({seconds/60:.1f} min)" if seconds >= 60 else f"{seconds:.1f} s"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help=".h5oina file with EDS cube (+ electron image)")
    parser.add_argument("--elements", nargs="+", default=["C", "O", "Si", "Al"],
                        help="Elements to map, e.g. --elements C O Si Al (default) or Fe:L")
    parser.add_argument("--half-width", type=float, default=0.05,
                        help="Half-width of each energy window in keV (default: 0.05)")
    parser.add_argument("--slice", default="1", help="Slice name in the .h5oina file (default: 1)")
    parser.add_argument("--crop", type=int, default=None,
                        help="Square crop (top-left) in pixels, for quick tests")
    parser.add_argument("--mask-frac", type=float, default=None,
                        help="Observed fraction for a random mask, e.g. 0.3 (default: no mask)")
    parser.add_argument("--mask-mode",
                        choices=["count", "spatial", "spatial-independent"],
                        default="count",
                        help="count: keep fraction of nonzero voxels; spatial: keep fraction of "
                             "pixels, same 2D mask in every channel; spatial-independent: independent "
                             "pixel mask per channel (default: count)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-electron", action=argparse.BooleanOptionalAction, default=False,
                        help="Train the dictionary on the electron image in the file (default: learn from EDS cube)")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--step", type=int, default=1, help="Patch stride for EDS reconstruction")
    parser.add_argument("--iter", type=int, default=20, dest="n_iter", help="Gibbs iterations")
    parser.add_argument("--electron-iter", type=int, default=None,
                        help="Iterations for electron dictionary training (default: --iter)")
    parser.add_argument("--electron-step", type=int, default=2,
                        help="Patch stride for electron dictionary training (default: 2)")
    parser.add_argument("--omega", type=float, default=10.0,
                        help="Spectral GP length-scale in channels (joint mode only; default: 10)")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--output", default=None, help="Figure path (default: figures/<stem>_bpfa_comparison.png)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    if args.mask_frac is not None and not (0.0 < args.mask_frac <= 1.0):
        raise ValueError("--mask-frac must be in (0, 1].")

    # --- Windows, voxel extraction, original maps -------------------------
    t_start = time.perf_counter()
    with h5py.File(input_path, "r") as f:
        windows, elem_meta, calib = resolve_windows(
            f, args.slice, args.elements, args.half_width
        )
    elements = list(windows)
    subchannels = sorted({c for chans in windows.values() for c in chans})
    sub_index = {c: i for i, c in enumerate(subchannels)}
    elem_subindices = {name: [sub_index[c] for c in windows[name]] for name in elements}
    print(f"Elements: {elements}; channels to reconstruct: {len(subchannels)} "
          f"({subchannels[0]}..{subchannels[-1]})", flush=True)

    # Need full shape first for crop handling.
    with h5py.File(input_path, "r") as f:
        _s, eds_grp = OIread._find_eds_group(f, slice_name=args.slice)
        hdr = eds_grp["Header"]
        ny_full = int(OIread._scalar(hdr.get("Y Cells"), 1))
        nx_full = int(OIread._scalar(hdr.get("X Cells"), 1))
    crop = (min(args.crop, ny_full), min(args.crop, nx_full)) if args.crop else None
    vox = extract_voxels(input_path, args.slice, subchannels, crop=crop)
    shape = vox["shape"]
    print(f"Cube navigation shape={shape} (full {vox['full_shape']}); "
          f"nonzero voxels in selected channels: {vox['y'].size}", flush=True)

    orig_maps = integrate_maps(vox["y"], vox["x"], vox["sub"], vox["val"], shape, elem_subindices)

    # --- Random mask -------------------------------------------------------
    sparse_maps = None
    mask2d = None
    mask3d = None
    keep = None
    if args.mask_frac is not None:
        if args.mask_mode == "count":
            rng_m = np.random.default_rng(args.seed + 999983)
            keep = rng_m.random(vox["y"].size) < args.mask_frac
            sparse_maps = integrate_maps(
                vox["y"][keep], vox["x"][keep], vox["sub"][keep], vox["val"][keep],
                shape, elem_subindices,
            )
            print(f"Mask (count): kept {int(keep.sum())}/{vox['y'].size} nonzero voxels "
                  f"({args.mask_frac:.0%})", flush=True)
        elif args.mask_mode == "spatial-independent":
            mask3d = np.empty((shape[0], shape[1], len(subchannels)), dtype=bool)
            for c in range(len(subchannels)):
                mask3d[:, :, c] = generate_random_mask(
                    shape, args.mask_frac, seed=args.seed + 1000 * c)
            kv = mask3d[vox["y"], vox["x"], vox["sub"]]
            sparse_maps = integrate_maps(
                vox["y"][kv], vox["x"][kv], vox["sub"][kv], vox["val"][kv],
                shape, elem_subindices,
            )
            print(f"Mask (spatial-independent): kept {int(mask3d.sum())}/{mask3d.size} voxels "
                  f"({args.mask_frac:.0%} per channel)", flush=True)
        else:  # spatial
            mask2d = generate_random_mask(shape, args.mask_frac, seed=args.seed)
            sparse_maps = {k: (v * mask2d).astype(np.float32) for k, v in orig_maps.items()}
            print(f"Mask (spatial): kept {int(mask2d.sum())}/{mask2d.size} pixels "
                  f"({args.mask_frac:.0%})", flush=True)

    # --- Reconstruction -----------------------------------------------------
    train_time = 0.0
    train_losses = []
    if args.train_electron:
        A_e, train_time, train_losses, escale = train_electron_dictionary(
            input_path, args.slice, shape,
            patch_size=args.patch_size, K=args.K,
            n_iter=args.n_iter if args.electron_iter is None else args.electron_iter,
            step=args.electron_step, seed=args.seed, device=args.device,
        )
        dict_source = "electron image (in-file)"
        # Observed positions per channel.
        order, starts = group_by_channel(vox, len(subchannels))
        y_s, x_s = vox["y"][order], vox["x"][order]
        obs_by_channel = {}
        if args.mask_frac is None:
            for c in range(len(subchannels)):
                lo, hi = int(starts[c]), int(starts[c + 1])
                obs_by_channel[c] = (y_s[lo:hi], x_s[lo:hi])
        elif args.mask_mode == "count":
            keep_s = keep[order]
            for c in range(len(subchannels)):
                lo, hi = int(starts[c]), int(starts[c + 1])
                sel = keep_s[lo:hi]
                obs_by_channel[c] = (y_s[lo:hi][sel], x_s[lo:hi][sel])
        elif args.mask_mode == "spatial-independent":
            for c in range(len(subchannels)):
                obs_by_channel[c] = np.nonzero(mask3d[:, :, c])
        else:  # spatial
            my, mx = np.nonzero(mask2d)
            for c in range(len(subchannels)):
                obs_by_channel[c] = (my, mx)
        rec_maps, recon_info = reconstruct_per_channel(
            vox, shape, subchannels, elem_subindices, A_e,
            patch_size=args.patch_size, n_iter=args.n_iter, step=args.step,
            device=args.device, seed=args.seed, obs_by_channel=obs_by_channel,
        )
    else:
        dict_source = "EDS cube (joint)"
        if args.mask_frac is not None and args.mask_mode in ("spatial", "spatial-independent"):
            # Sparse-direct spatial support (no dense subcube), processed in
            # channel groups sized to the entry budget so arbitrary ratios
            # run in bounded memory. Each group is a joint problem over its
            # subchannels (per-group dictionary); element maps accumulate.
            if args.mask_mode == "spatial":
                counts_pc = np.full(len(subchannels), int(mask2d.sum()), dtype=np.int64)
                mask_arg = mask2d
            else:
                counts_pc = mask3d.sum(axis=(0, 1)).astype(np.int64)
                mask_arg = mask3d
            groups = channel_groups(counts_pc, args.patch_size, args.step)
            if len(groups) > 1:
                print(f"Spatial joint: {len(groups)} channel groups "
                      f"(entry budget {MAX_PATCH_ENTRIES:,})", flush=True)
            rec_maps = {name: np.zeros(shape, dtype=np.float32) for name in elem_subindices}
            infos = []
            for grp in groups:
                if not grp:
                    continue
                g0 = grp[0]
                gset = set(grp)
                elem_g = {}
                for name, subs in elem_subindices.items():
                    remapped = [s - g0 for s in subs if s in gset]
                    if remapped:
                        elem_g[name] = remapped
                sel = np.isin(vox["sub"], grp)
                vox_g = {
                    "y": vox["y"][sel], "x": vox["x"][sel],
                    "sub": (vox["sub"][sel] - g0).astype(np.int32),
                    "val": vox["val"][sel],
                }
                mask_g = mask_arg if args.mask_mode == "spatial" else mask_arg[:, :, g0:g0 + len(grp)]
                support = build_spatial_support(vox_g, shape, len(grp), mask_g)
                rec_g, info_g = reconstruct_joint(
                    vox_g, shape, subchannels[g0:g0 + len(grp)], elem_g,
                    patch_size=args.patch_size, n_iter=args.n_iter, K=args.K,
                    step=args.step, omega=args.omega, device=args.device,
                    seed=args.seed, support=support,
                )
                del support, vox_g
                for name in elem_g:
                    rec_maps[name] += np.asarray(rec_g[name], dtype=np.float32)
                del rec_g
                infos.append(info_g)
            recon_info = {
                "reconstruction_time_s": float(sum(i.get("reconstruction_time_s", 0.0) for i in infos)),
                "sampler_time_s": float(sum(i.get("sampler_time_s", 0.0) for i in infos)),
                "folding_time_s": float(sum(i.get("folding_time_s", 0.0) for i in infos)),
                "channel_groups": len(infos),
                "group_size_max": max((len(g) for g in groups), default=0),
                "losses": infos[-1].get("losses", []) if infos else [],
                "final_mse": float(infos[-1].get("final_mse", float("nan"))) if infos else float("nan"),
            }
        else:
            if args.mask_frac is None:
                support = (vox["y"], vox["x"], vox["sub"], vox["val"])
            else:  # count
                support = (vox["y"][keep], vox["x"][keep], vox["sub"][keep], vox["val"][keep])
            rec_maps, recon_info = reconstruct_joint(
                vox, shape, subchannels, elem_subindices,
                patch_size=args.patch_size, n_iter=args.n_iter, K=args.K,
                step=args.step, omega=args.omega, device=args.device,
                seed=args.seed, support=support,
            )

    # --- Outputs ------------------------------------------------------------
    for name in elements:
        smsg = f" sparse={sparse_maps[name].sum():.1f}" if sparse_maps is not None else ""
        print(f"{name}: orig sum={orig_maps[name].sum():.1f}{smsg} rec sum={rec_maps[name].sum():.1f} "
              f"rec range=[{rec_maps[name].min():.4g}, {rec_maps[name].max():.4g}]", flush=True)

    if args.output:
        fig_path = Path(args.output)
    else:
        fig_path = REPO_ROOT / "figures" / f"{input_path.stem}_bpfa_comparison.png"

    recon_time = float(recon_info.get("reconstruction_time_s", 0.0))
    mask_desc = "none" if args.mask_frac is None else f"{args.mask_frac:.0%} ({args.mask_mode})"
    title_lines = [
        f"{input_path.stem} — BPFA reconstruction ({dict_source})",
        f"Iterations: {args.n_iter} | K: {args.K} | Step: {args.step} | Patch size: {args.patch_size} | "
        f"Device: {args.device}" + ("" if args.train_electron else f" | Spectral GP omega: {args.omega:g} channels"),
        f"Mask: {mask_desc} | Reconstruction time: {fmt_time(recon_time)}"
        + (f" | Dictionary training: {fmt_time(train_time)}" if args.train_electron else ""),
    ]
    make_figure(orig_maps, sparse_maps, rec_maps, elem_meta, "\n".join(title_lines), fig_path, dpi=args.dpi)

    maps_out = {f"orig_{k}": v for k, v in orig_maps.items()}
    maps_out.update({f"rec_{k}": v for k, v in rec_maps.items()})
    if sparse_maps is not None:
        maps_out.update({f"sparse_{k}": v for k, v in sparse_maps.items()})
    npz_path = fig_path.with_name(fig_path.stem + "_maps.npz")
    np.savez_compressed(npz_path, **maps_out)

    summary = {
        "input": str(input_path),
        "elements": elements,
        "energy_windows_kev": {k: [float(elem_meta[k][0] - args.half_width),
                                   float(elem_meta[k][0] + args.half_width)] for k in elements},
        "channels_reconstructed": [int(c) for c in subchannels],
        "shape": list(shape),
        "mask_frac": args.mask_frac,
        "mask_mode": (args.mask_mode if args.mask_frac is not None else None),
        "train_electron": bool(args.train_electron),
        "patch_size": args.patch_size, "K": args.K, "step": args.step,
        "n_iter": args.n_iter, "omega": args.omega, "device": args.device, "seed": args.seed,
        "dictionary_training_time_s": train_time,
        "reconstruction": recon_info,
        "total_time_s": time.perf_counter() - t_start,
        "figure": str(fig_path), "maps_npz": str(npz_path),
    }
    json_path = fig_path.with_name(fig_path.stem + "_summary.json")
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved maps: {npz_path}\nSaved summary: {json_path}", flush=True)


if __name__ == "__main__":
    main()
