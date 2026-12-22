"""Element line energies and EDS energy-window helpers.

K-alpha / L-alpha energies (keV) for the elements commonly mapped in
SEM-EDS garnet work (subset of the table used by
``BPFA-python/h5oina_reconstruct.py`` in this repository).
"""

from __future__ import annotations

import math
import re

import numpy as np

from .patches import _as_int

K_ALPHA_KEV = {
    "B": 0.183, "C": 0.277, "N": 0.392, "O": 0.525, "F": 0.677,
    "Na": 1.041, "Mg": 1.254, "Al": 1.487, "Si": 1.740, "P": 2.013,
    "S": 2.307, "Cl": 2.622, "K": 3.313, "Ca": 3.691, "Sc": 4.090,
    "Ti": 4.511, "V": 4.952, "Cr": 5.415, "Mn": 5.895, "Fe": 6.399,
    "Co": 6.930, "Ni": 7.478, "Cu": 8.048, "Zn": 8.639, "Ga": 9.252,
    "Ge": 9.886, "As": 10.544, "Se": 11.222, "Br": 11.924, "Sr": 14.165,
    "Y": 14.958, "Zr": 15.775,
}

L_ALPHA_KEV = {
    "Ca": 0.341, "Ti": 0.452, "Cr": 0.573, "Mn": 0.637, "Fe": 0.705,
    "Co": 0.776, "Ni": 0.851, "Cu": 0.930, "Zn": 1.012, "Ga": 1.098,
    "Ge": 1.188, "As": 1.282, "Se": 1.379, "Br": 1.480, "Sr": 1.806,
    "Y": 1.923, "Zr": 2.042, "Nb": 2.166, "Mo": 2.293,
}

# Atomic numbers for the tabulated elements (for Z-ordering).
ATOMIC_NUMBER = {
    "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Mg": 12, "Al": 13,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "K": 19, "Ca": 20, "Sc": 21,
    "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28,
    "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35,
    "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
}


def _finite_float(value, name: str) -> float:
    """``value`` as a finite float, rejecting bools/strings/NaN/inf."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a number, got bool.")
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def parse_element_token(token: str) -> tuple[str, str | None]:
    """Parse ``El``, ``El:K`` or ``El:L`` into ``(symbol, family|None)``."""
    token = str(token).strip()
    family = None
    symbol = token
    for sep in (":", "-"):
        if sep in token:
            symbol, fam = token.split(sep, 1)
            family = fam.strip().upper()
            break
    symbol = symbol.strip().capitalize()
    if not re.fullmatch(r"[A-Z][a-z]?", symbol):
        raise ValueError(f"Cannot parse element symbol in {token!r}.")
    if family is not None and family not in ("K", "L"):
        raise ValueError(f"Unknown line family in {token!r}; use K or L.")
    return symbol, family


def line_family_from_line(line: str | None) -> str | None:
    """Infer ``"K"``/``"L"`` from an X-ray line label such as ``"Fe Lα1,2"``."""
    if not line:
        return None
    text = str(line)
    if "Lα" in text:
        return "L"
    if "Kα" in text:
        return "K"
    parts = text.split()
    if parts and parts[-1][:1] == "L":
        return "L"
    if parts and parts[-1][:1] == "K":
        return "K"
    return None


def element_energy(symbol: str, family: str | None = None) -> tuple[float, str]:
    """Return ``(energy_kev, family)`` for an element/line token."""
    symbol, parsed = parse_element_token(symbol)
    if family is not None:
        fam = str(family).strip().upper()
        if fam not in ("K", "L"):
            raise ValueError(
                f"Unknown line family {family!r}; use 'K' or 'L'."
            )
    else:
        fam = parsed or "K"
    table = L_ALPHA_KEV if fam == "L" else K_ALPHA_KEV
    if symbol not in table:
        raise ValueError(
            f"No {fam}-line energy tabulated for element {symbol!r}. "
            f"Known Kα: {sorted(K_ALPHA_KEV)}; Lα: {sorted(L_ALPHA_KEV)}."
        )
    return table[symbol], fam


def channel_windows(
    *,
    start_kev: float,
    width_kev: float,
    n_channels: int,
    tokens,
    half_width_kev: float = 0.05,
) -> dict[str, list[int]]:
    """Global spectrum channel indices per element, ``±half_width_kev``.

    Returns ``{symbol: [channel, ...]}`` (channel ``c`` covers
    ``[start + c*width, start + (c+1)*width)`` keV).  If several tokens
    name the same element (e.g. ``"Fe:K"`` and ``"Fe:L"``), their
    windows are unioned under the single symbol key rather than the
    later token overwriting the earlier one.
    """
    # NaN comparisons are all False, so finiteness must be checked
    # explicitly or NaN inputs slip through to math.floor(nan).
    width_kev = _finite_float(width_kev, "width_kev")
    start_kev = _finite_float(start_kev, "start_kev")
    half_width_kev = _finite_float(half_width_kev, "half_width_kev")
    n_channels = _as_int(n_channels, "n_channels")
    if width_kev <= 0 or n_channels < 1:
        raise ValueError("width_kev must be > 0 and n_channels >= 1.")
    if half_width_kev <= 0:
        raise ValueError("half_width_kev must be > 0.")
    if isinstance(tokens, str):
        tokens = [tokens]
    else:
        try:
            tokens = list(tokens)
        except TypeError as exc:
            raise TypeError(
                "tokens must be an element token or an iterable of tokens."
            ) from exc
    if not tokens:
        raise ValueError("tokens must contain at least one element token.")
    windows: dict[str, list[int]] = {}
    for token in tokens:
        symbol, family = parse_element_token(token)
        energy, _fam = element_energy(symbol, family)
        # Channels intersecting [energy-half, energy+half]: channel c
        # covers [start+c*width, start+(c+1)*width), so the last
        # included channel starts strictly below the upper edge.
        # The 1e-9 snap stops float representation error from pulling
        # in the channel that starts exactly at the upper edge (or
        # dropping the one starting exactly at the lower edge).
        lo = math.floor((energy - half_width_kev - start_kev) / width_kev + 1e-9)
        hi = math.ceil((energy + half_width_kev - start_kev) / width_kev - 1e-9)
        lo = max(lo, 0)
        hi = min(hi, n_channels)
        if hi <= lo:
            raise ValueError(
                f"Empty energy window for {symbol} at {energy} keV "
                f"(calibration start={start_kev} keV width={width_kev} keV, "
                f"n_channels={n_channels})."
            )
        # Union with any earlier token for the same symbol (e.g. the
        # other line family) instead of overwriting it.
        windows[symbol] = sorted(set(windows.get(symbol, [])) | set(range(lo, hi)))
    return windows


__all__ = [
    "ATOMIC_NUMBER",
    "K_ALPHA_KEV",
    "L_ALPHA_KEV",
    "channel_windows",
    "element_energy",
    "line_family_from_line",
    "parse_element_token",
]
