"""Аеродинамічні поляри перерізів.

Основне джерело — NeuralFoil (нейромережевий сурогат XFoil, працює офлайн, швидкий).
Резервне — аналітична модель тонкого профілю (для тестів і швидких оцінок).
Поза діапазоном |alpha| ~ 20-35 град поляри плавно переходять у модель плоскої пластини,
щоб BEMT мав визначені Cl, Cd для будь-якого кута.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .geometry import naca4_coordinates

ALPHA_GRID = np.arange(-25.0, 30.01, 0.5)           # град
RE_GRID = np.geomspace(1.0e4, 1.0e6, 13)


def _smoothstep(x, a, b):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


@dataclass
class Polar:
    alpha_deg: np.ndarray   # (na,)
    re: np.ndarray          # (nr,)
    cl: np.ndarray          # (nr, na)
    cd: np.ndarray          # (nr, na)
    label: str = ""

    def __call__(self, alpha_rad, re):
        """Векторизована інтерполяція: alpha (рад), Re -> (Cl, Cd)."""
        alpha_rad = np.asarray(alpha_rad, dtype=float)
        re = np.broadcast_to(np.asarray(re, dtype=float), alpha_rad.shape)
        # звести кут до [-pi, pi)
        a = (alpha_rad + np.pi) % (2 * np.pi) - np.pi
        a_deg = np.rad2deg(a)
        lr = np.log(np.clip(re, self.re[0], self.re[-1]))
        lgrid = np.log(self.re)
        j = np.clip(np.searchsorted(lgrid, lr) - 1, 0, lgrid.size - 2)
        w = (lr - lgrid[j]) / (lgrid[j + 1] - lgrid[j])
        ac = np.clip(a_deg, self.alpha_deg[0], self.alpha_deg[-1])
        i = np.clip(np.searchsorted(self.alpha_deg, ac) - 1, 0, self.alpha_deg.size - 2)
        u = (ac - self.alpha_deg[i]) / (self.alpha_deg[i + 1] - self.alpha_deg[i])

        def bil(tab):
            return ((1 - w) * ((1 - u) * tab[j, i] + u * tab[j, i + 1])
                    + w * ((1 - u) * tab[j + 1, i] + u * tab[j + 1, i + 1]))

        cl_t, cd_t = bil(self.cl), bil(self.cd)
        # плоска пластина (пост-зрив)
        cl_fp = 2.0 * np.sin(a) * np.cos(a)
        cd_fp = 2.0 * np.sin(a) ** 2 + 0.02
        hi = self.alpha_deg[-1] - 5.0
        lo = self.alpha_deg[0] + 5.0
        wf = np.where(a_deg >= 0, _smoothstep(a_deg, hi - 10.0, hi), _smoothstep(-a_deg, -lo - 10.0, -lo))
        cl = (1 - wf) * cl_t + wf * cl_fp
        cd = (1 - wf) * cd_t + wf * np.maximum(cd_fp, cd_t)
        return cl, cd



def polar_from_table(alpha_deg, cl, cd, label: str = "") -> Polar:
    """Поляра з таблиці (одне число Re). Поза діапазоном таблиці — плавний перехід
    до плоскої пластини на 8 град, далі сітка ALPHA_GRID; Re-залежності немає."""
    a = np.asarray(alpha_deg, float)
    o = np.argsort(a)
    a, cl, cd = a[o], np.asarray(cl, float)[o], np.asarray(cd, float)[o]
    g = ALPHA_GRID
    ar = np.deg2rad(g)
    cl_fp, cd_fp = 2.0 * np.sin(ar) * np.cos(ar), 2.0 * np.sin(ar) ** 2 + 0.02
    cl_t, cd_t = np.interp(g, a, cl), np.interp(g, a, cd)
    w = np.where(g > a[-1], _smoothstep(g, a[-1], a[-1] + 8.0), np.where(g < a[0], _smoothstep(-g, -a[0], -a[0] + 8.0), 0.0))
    cl_g = (1 - w) * cl_t + w * cl_fp
    cd_g = (1 - w) * cd_t + w * np.maximum(cd_fp, cd_t)
    re = np.array([1.0e3, 1.0e7])
    return Polar(g.copy(), re, np.vstack([cl_g, cl_g]), np.vstack([cd_g, cd_g]), label=label)


def blend_polars(p1: Polar, p2: Polar, w: float) -> Polar:
    return Polar(p1.alpha_deg, p1.re, (1 - w) * p1.cl + w * p2.cl, (1 - w) * p1.cd + w * p2.cd, label=p1.label)


def thin_airfoil_zero_lift(m: float, p: float) -> float:
    """Кут нульової підйомної сили NACA 4-digit за теорією тонкого профілю, рад."""
    if m <= 0 or not (0 < p < 1):
        return 0.0
    th = np.linspace(0, np.pi, 2001)
    x = 0.5 * (1 - np.cos(th))
    dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    return float(-np.trapezoid(dyc * (np.cos(th) - 1), th) / np.pi)


@lru_cache(maxsize=256)
def neuralfoil_polar(m: float, p: float, t: float, n_crit: float = 9.0, model_size: str = "large") -> Polar:
    import neuralfoil as nf

    coords = naca4_coordinates(m, p, t, n=80)
    A, Rg = np.meshgrid(ALPHA_GRID, RE_GRID)
    res = nf.get_aero_from_coordinates(
        coordinates=coords, alpha=A.ravel(), Re=Rg.ravel(), n_crit=n_crit, model_size=model_size
    )
    cl = np.asarray(res["CL"]).reshape(A.shape)
    cd = np.maximum(np.asarray(res["CD"]).reshape(A.shape), 1e-3)
    return Polar(ALPHA_GRID.copy(), RE_GRID.copy(), cl, cd, label=f"NF NACA m={m} p={p} t={t}")


@lru_cache(maxsize=256)
def thin_airfoil_polar(m: float, p: float, t: float, cl_max: float = 1.1) -> Polar:
    """Проста аналітична поляра: Cl = 2*pi*0.9*(a - a0) з насиченням, Cd = Cd0(Re) + k*Cl^2."""
    a0 = -np.deg2rad(115.0 * m)  # ~ -1.15 град на 1% кривизни
    A, Rg = np.meshgrid(np.deg2rad(ALPHA_GRID), RE_GRID)
    cl_lin = 2 * np.pi * 0.9 * (A - a0)
    cl = cl_max * np.tanh(cl_lin / cl_max)
    cd0 = 0.0065 + 1.3 * t * 0.05 + 0.6 / np.sqrt(Rg)
    cd = cd0 + 0.012 * cl ** 2 + 0.8 * np.maximum(np.abs(cl_lin) - cl_max, 0) ** 2 * 0.05
    return Polar(ALPHA_GRID.copy(), RE_GRID.copy(), cl, cd, label=f"thin m={m} t={t}")


def polars_for_blade(blade, source: str = "neuralfoil", n_crit: float = 9.0, thickness_step: float = 0.005):
    """Список поляр для кожного елемента (з кешуванням за округленою товщиною)."""
    if hasattr(blade.design, "polar_at"):          # таблична геометрія з власними полярами
        return [blade.design.polar_at(x) for x in blade.r / blade.R]
    out = []
    for m, p, t in zip(blade.camber, blade.camber_pos, blade.thickness):
        tq = round(round(float(t) / thickness_step) * thickness_step, 4)
        key = (round(float(m), 4), round(float(p), 3), tq)
        if source == "neuralfoil":
            out.append(neuralfoil_polar(*key, n_crit=n_crit))
        elif source == "thin":
            out.append(thin_airfoil_polar(*key))
        else:
            raise ValueError(f"невідоме джерело поляр: {source}")
    return out
