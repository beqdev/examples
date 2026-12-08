"""Параметрична геометрія пропелера.

Система координат (для всіх модулів):
  * вісь обертання +z, тяга діє на гвинт у напрямку +z (вгору), потік іде вниз (-z);
  * гвинт обертається проти годинникової стрілки, якщо дивитися зверху (Omega > 0 навколо +z);
  * лопать з азимутом 0 лежить уздовж +x, рухається в бік +y, тобто передня кромка з боку +y.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

INCH = 0.0254


def naca4(m: float, p: float, t: float, n: int = 40, te_thickness: float = 0.0):
    """Профіль NACA 4-digit. Повертає (x, y_upper, y_lower) у частках хорди.

    x від 0 (передня кромка) до 1 (задня кромка), косинусне розбиття.
    te_thickness — товщина задньої кромки в частках хорди (додається лінійно).
    """
    beta = np.linspace(0.0, np.pi, n + 1)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
    yt = yt - x * yt[-1] + 0.5 * te_thickness * x
    if m > 0 and 0 < p < 1:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    # Повернути на спільну сітку x (для простих поверхонь) інтерполяцією
    yu_i = np.interp(x, xu, yu)
    yl_i = np.interp(x, xl, yl)
    return x, yu_i, yl_i


def naca4_coordinates(m: float, p: float, t: float, n: int = 60) -> np.ndarray:
    """Координати у форматі Selig (TE -> верх -> LE -> низ -> TE) для NeuralFoil."""
    x, yu, yl = naca4(m, p, t, n)
    upper = np.c_[x[::-1], yu[::-1]]
    lower = np.c_[x[1:], yl[1:]]
    return np.vstack([upper, lower])


@dataclass
class PropellerDesign:
    """Параметричний опис пропелера. Довжини хорди/зсувів задаються в частках радіуса R."""

    name: str
    diameter_in: float
    pitch_in: float
    n_blades: int = 3
    hub_ratio: float = 0.12                 # r_hub / R
    # Хорда (c/R)
    chord_root: float = 0.16
    chord_max: float = 0.20
    x_chord_max: float = 0.40
    chord_tip: float = 0.09
    planform: str = "taper"                 # "taper" | "elliptic"
    # Крутка: геометричний крок + розвантаження кінця (washout)
    washout_deg: float = 0.0                # зменшення кута біля кінця, градуси
    washout_start: float = 0.7              # r/R, з якого починається washout
    pitch_root_add_deg: float = 0.0         # додатковий кут біля кореня (лінійно спадає до 0 на x=0.5)
    beta_max_deg: float = 40.0              # обмеження кута біля маточини (реальні лопаті не мають 60+ град)
    # Профіль NACA 4-digit
    camber: float = 0.05
    camber_pos: float = 0.40
    thickness_root: float = 0.12
    thickness_tip: float = 0.07
    te_thickness_mm: float = 0.4            # товщина задньої кромки (для шуму затупленості)
    te_angle_deg: float = 14.0              # кут задньої кромки Psi (BPM)
    # Стріловидність/винос (rake) лінії чверті хорди
    sweep_tip: float = 0.0                  # зсув кінця назад (проти обертання), частки R
    sweep_start: float = 0.5                # r/R, з якого починається зсув
    rake_tip: float = 0.0                   # осьовий зсув кінця (+ вгору), частки R
    # Кінець лопаті та розташування лопатей
    tip_shape: str = "round"                # "round" | "flat" (модель шуму кінцевого вихору)
    blade_azimuths_deg: Sequence[float] | None = None
    notes: str = ""

    # ---- похідні ----
    @property
    def radius(self) -> float:
        return 0.5 * self.diameter_in * INCH

    @property
    def azimuths(self) -> np.ndarray:
        if self.blade_azimuths_deg is None:
            return 2.0 * np.pi * np.arange(self.n_blades) / self.n_blades
        az = np.deg2rad(np.asarray(self.blade_azimuths_deg, dtype=float))
        if az.size != self.n_blades:
            raise ValueError("blade_azimuths_deg має містити n_blades значень")
        return az

    def chord_ratio(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        h = self.hub_ratio
        s_in = np.clip((x - h) / max(self.x_chord_max - h, 1e-9), 0, 1)
        c_in = self.chord_root + (self.chord_max - self.chord_root) * (3 * s_in ** 2 - 2 * s_in ** 3)
        s_out = np.clip((x - self.x_chord_max) / (1.0 - self.x_chord_max), 0, 1)
        if self.planform == "elliptic":
            c_out = self.chord_tip + (self.chord_max - self.chord_tip) * np.sqrt(np.clip(1 - s_out ** 2, 0, 1))
        elif self.planform == "taper":
            c_out = self.chord_max + (self.chord_tip - self.chord_max) * s_out
        else:
            raise ValueError(f"невідомий planform: {self.planform}")
        return np.where(x <= self.x_chord_max, c_in, c_out)

    def beta(self, r: np.ndarray) -> np.ndarray:
        """Геометричний кут установки перерізу, рад."""
        r = np.asarray(r, dtype=float)
        x = r / self.radius
        b = np.arctan(self.pitch_in * INCH / (2 * np.pi * r))
        w = np.clip((x - self.washout_start) / max(1.0 - self.washout_start, 1e-9), 0, 1)
        b = b - np.deg2rad(self.washout_deg) * w
        root = np.clip((0.5 - x) / max(0.5 - self.hub_ratio, 1e-9), 0, 1)
        b = b + np.deg2rad(self.pitch_root_add_deg) * root
        return np.minimum(b, np.deg2rad(self.beta_max_deg))

    def thickness_ratio(self, x: np.ndarray) -> np.ndarray:
        s = np.clip((np.asarray(x) - self.hub_ratio) / (1 - self.hub_ratio), 0, 1)
        return self.thickness_root + (self.thickness_tip - self.thickness_root) * s

    def sweep_ratio(self, x: np.ndarray) -> np.ndarray:
        s = np.clip((np.asarray(x) - self.sweep_start) / max(1 - self.sweep_start, 1e-9), 0, 1)
        return self.sweep_tip * s ** 2

    def rake_ratio(self, x: np.ndarray) -> np.ndarray:
        s = np.clip((np.asarray(x) - self.hub_ratio) / (1 - self.hub_ratio), 0, 1)
        return self.rake_tip * s ** 2

    def section_profile(self, x: float, n_chord: int, te_thickness: float):
        """Профіль перерізу на r/R = x: (xc, y_upper, y_lower) у частках хорди."""
        return naca4(self.camber, self.camber_pos, float(self.thickness_ratio(x)), n_chord, te_thickness=te_thickness)

    def with_(self, **kw) -> "PropellerDesign":
        return replace(self, **kw)

    def discretize(self, n_elements: int = 30) -> "BladeGeometry":
        R = self.radius
        u = np.linspace(0, 1, n_elements + 1)
        # згущення до кінця лопаті
        x_edges = self.hub_ratio + (1 - self.hub_ratio) * np.sin(0.5 * np.pi * u)
        x = 0.5 * (x_edges[1:] + x_edges[:-1])
        r = x * R
        return BladeGeometry(
            design=self,
            R=R,
            r_hub=self.hub_ratio * R,
            r=r,
            dr=np.diff(x_edges) * R,
            r_edges=x_edges * R,
            chord=self.chord_ratio(x) * R,
            beta=self.beta(r),
            thickness=self.thickness_ratio(x),
            camber=np.full_like(x, self.camber),
            camber_pos=np.full_like(x, self.camber_pos),
            sweep=self.sweep_ratio(x) * R,
            rake=self.rake_ratio(x) * R,
            azimuths=self.azimuths,
        )


@dataclass
class BladeGeometry:
    """Дискретизована лопать (центри елементів) + розташування лопатей."""

    design: PropellerDesign
    R: float
    r_hub: float
    r: np.ndarray
    dr: np.ndarray
    r_edges: np.ndarray
    chord: np.ndarray
    beta: np.ndarray
    thickness: np.ndarray
    camber: np.ndarray
    camber_pos: np.ndarray
    sweep: np.ndarray
    rake: np.ndarray
    azimuths: np.ndarray
    extras: dict = field(default_factory=dict)

    @property
    def n_blades(self) -> int:
        return int(self.azimuths.size)

    def quarter_chord_points(self) -> np.ndarray:
        """Точки 1/4 хорди лопаті з азимутом 0, форма (n, 3)."""
        return np.c_[self.r, -self.sweep, self.rake]

    def section_points(self, r_values: np.ndarray, n_chord: int = 16):
        """Точки поверхні перерізів на заданих радіусах (лопать з азимутом 0).

        Повертає масив (n_r, 2*n_chord+1, 3): обхід TE(низ) -> LE -> TE(верх).
        Перерізи повернуті на кут beta навколо радіальної осі, опорна точка — 1/4 хорди.
        """
        d = self.design
        R = self.R
        r_values = np.asarray(r_values, dtype=float)
        x = r_values / R
        c = d.chord_ratio(x) * R
        b = d.beta(r_values)
        t = d.thickness_ratio(x)
        sw = d.sweep_ratio(x) * R
        rk = d.rake_ratio(x) * R
        out = np.zeros((x.size, 2 * n_chord + 1, 3))
        for i in range(x.size):
            te = min(d.te_thickness_mm * 1e-3 / max(c[i], 1e-6), 0.5 * t[i])
            xc, yu, yl = d.section_profile(x[i], n_chord, te)
            xs = np.r_[xc[::-1], xc[1:]]
            zs = np.r_[yl[::-1], yu[1:]]
            # локальні: tangential (вперед, +y) = (0.25 - x)c, нормаль = z*c
            ty = (0.25 - xs) * c[i]
            tz = zs * c[i]
            cb, sb = np.cos(b[i]), np.sin(b[i])
            out[i, :, 0] = r_values[i]
            out[i, :, 1] = ty * cb - tz * sb - sw[i]
            out[i, :, 2] = ty * sb + tz * cb + rk[i]
        return out

    def section_area(self) -> np.ndarray:
        """Площа поперечного перерізу кожного елемента, м^2."""
        pts = self.section_points(self.r, n_chord=40)
        y, z = pts[:, :, 1], pts[:, :, 2]
        return 0.5 * np.abs(np.sum(y * np.roll(z, -1, axis=1) - np.roll(y, -1, axis=1) * z, axis=1))
