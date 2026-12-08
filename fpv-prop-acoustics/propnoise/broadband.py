"""Широкосмуговий шум ротора: BPM для кожного елемента лопаті, усереднений за обертом.

Для кожного азимута лопаті рахуються кути директивності BPM у системі задньої кромки
та доплерівський зсув частоти f_obs = f_src / (1 - M_r). Середнє за часом приймача
береться з вагою (1 - M_r) (dt = (1 - M_r) dtau). Лопаті некогерентні: енергія множиться на B.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bpm
from .atmosphere import Air
from .spectra import db_sum

MECHANISMS = ("tbl_p", "tbl_s", "tbl_alpha", "lbl_vs", "bluntness", "tip")


@dataclass
class BroadbandResult:
    centers: np.ndarray
    levels: dict           # механізм -> рівні в 1/3-октавних смугах, дБ

    @property
    def total(self) -> np.ndarray:
        return db_sum(np.vstack([self.levels[k] for k in self.levels]), axis=0)


def rotor_broadband_noise(res, observer, centers, air: Air | None = None, trip: str = "heavy",
                          n_azimuth: int = 24, include_lbl: bool | None = None,
                          alpha_mode: str = "geometric") -> BroadbandResult:
    """alpha_mode: "geometric" — кут атаки відносно хорди (як в OpenFAST);
    "zero_lift" — відносно лінії нульової підйомної сили (еквівалент симетричного профілю)."""
    air = air or Air()
    b = res.blade
    d = b.design
    x_obs = np.asarray(observer, dtype=float)
    omega = res.omega
    include_lbl = (trip == "none") if include_lbl is None else include_lbl
    h_te = d.te_thickness_mm * 1e-3
    a_ref = res.alpha - res.alpha_zl if alpha_mode == "zero_lift" else res.alpha
    alpha_star = np.clip(np.abs(np.rad2deg(a_ref)), 0.0, 25.0)

    energy = {k: np.zeros_like(centers) for k in MECHANISMS}
    psis = 2 * np.pi * np.arange(n_azimuth) / n_azimuth
    n_el = b.r.size
    for k in range(n_el):
        c, beta, U = b.chord[k], b.beta[k], res.W[k]
        te0 = np.array([b.r[k], -0.75 * c * np.cos(beta) - b.sweep[k], -0.75 * c * np.sin(beta) + b.rake[k]])
        xe0 = np.array([0.0, -np.cos(beta), -np.sin(beta)])
        ye0 = np.array([1.0, 0.0, 0.0])
        ze0 = np.array([0.0, -np.sin(beta), np.cos(beta)])
        acc = {m: np.zeros_like(centers) for m in MECHANISMS}
        wsum = 0.0
        for psi in psis:
            cs, sn = np.cos(psi), np.sin(psi)
            Rz = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])
            te, xe, ye, ze = Rz @ te0, Rz @ xe0, Rz @ ye0, Rz @ ze0
            rv = x_obs - te
            r = np.linalg.norm(rv)
            lx, ly, lz = rv @ xe, rv @ ye, rv @ ze
            theta = np.arccos(np.clip(lx / r, -1, 1))
            phi = np.arctan2(abs(lz), ly)
            v = omega * np.array([-te[1], te[0], 0.0])
            Mr = (v @ rv) / (r * air.c0)
            w = 1.0 - Mr
            f_src = centers * w
            args = (alpha_star[k], c, U, b.dr[k], r, theta, phi, air.c0, air.nu)
            sp, ss, sa = bpm.tbl_te(f_src, *args, trip=trip)
            lv = {
                "tbl_p": sp, "tbl_s": ss, "tbl_alpha": sa,
                "lbl_vs": bpm.lbl_vs(f_src, *args) if include_lbl else np.full_like(centers, -100.0),
                "bluntness": bpm.bluntness(f_src, *args, h=h_te, psi_deg=d.te_angle_deg, trip=trip),
                "tip": (bpm.tip_vortex(f_src, alpha_star[k], c, U, r, theta, phi, air.c0, d.tip_shape == "round")
                        if k == n_el - 1 else np.full_like(centers, -100.0)),
            }
            for m in MECHANISMS:
                acc[m] += w * 10 ** (lv[m] / 10)
            wsum += 1.0
        for m in MECHANISMS:
            energy[m] += acc[m] / wsum
    B = b.n_blades
    levels = {}
    for m in MECHANISMS:
        with np.errstate(divide="ignore"):
            levels[m] = 10 * np.log10(np.maximum(B * energy[m], 1e-30))
    return BroadbandResult(centers, levels)
