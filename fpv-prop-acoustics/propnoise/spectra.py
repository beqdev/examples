"""Утиліти спектрів: 1/3-октавні смуги, A-зважування, сумування рівнів."""
from __future__ import annotations

import numpy as np

from .atmosphere import P_REF


def third_octave_centers(f_min: float = 20.0, f_max: float = 20000.0) -> np.ndarray:
    """Точні (base-10) центральні частоти 1/3-октавних смуг."""
    k = np.arange(-20, 15)
    f = 1000.0 * 10.0 ** (k / 10.0)
    return f[(f >= f_min * 0.99) & (f <= f_max * 1.01)]


def band_edges(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return centers * 10 ** (-0.05), centers * 10 ** 0.05


def a_weighting(f: np.ndarray) -> np.ndarray:
    """A-зважування (IEC 61672), дБ."""
    f = np.asarray(f, dtype=float)
    f2 = f * f
    ra = (12194.0 ** 2 * f2 ** 2) / (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(ra) + 2.0


def db_sum(levels, axis=None) -> np.ndarray:
    """Енергетичне сумування рівнів у дБ."""
    levels = np.asarray(levels, dtype=float)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.sum(10.0 ** (levels / 10.0), axis=axis))


def spl_from_prms(p_rms) -> np.ndarray:
    p_rms = np.asarray(p_rms, dtype=float)
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(np.maximum(p_rms, 1e-30) / P_REF)


def tones_to_bands(tone_f: np.ndarray, tone_spl: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Розкласти дискретні тони по 1/3-октавних смугах (енергетична сума)."""
    lo, hi = band_edges(centers)
    out = np.full(centers.shape, -np.inf)
    for i in range(centers.size):
        m = (tone_f >= lo[i]) & (tone_f < hi[i])
        if np.any(m):
            out[i] = db_sum(tone_spl[m])
    return out


def overall(levels: np.ndarray, centers: np.ndarray, weighting: str = "A") -> float:
    levels = np.asarray(levels, dtype=float)
    if weighting.upper() == "A":
        levels = levels + a_weighting(centers)
    return float(db_sum(levels))
