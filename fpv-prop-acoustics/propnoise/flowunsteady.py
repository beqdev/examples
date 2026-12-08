"""Міст до FLOWUnsteady (рівень 2).

* ``export_database`` пише параметричну лопать у форматі бази роторів FLOWUnsteady
  (rotors/*.csv + airfoils/*.csv: контури та поляри NeuralFoil при робочому Re).
* ``load_database`` читає таку базу (наприклад, вбудований DJI9443) як ``TabulatedDesign``,
  щоб рахувати її моделлю рівня 1.

Угоди FLOWUnsteady / FLOWVLM (з вихідного коду FLOWVLM.Rotor):
  * pitchdist — геометричний кут перерізу до площини обертання, град;
  * sweepdist — положення передньої кромки, частки R, "+" = попереду радіальної осі (за обертанням);
  * heightdist — висота передньої кромки над площиною обертання, частки R;
  * airfoils — (pos, контур, поляра), pos = (r - Rhub)/(Rtip - Rhub) від 0 (корінь) до 1 (кінець);
  * поляри CSV: Alpha,Cl,Cd,Cm (vlm.ap.read_polar2), одне число Re на переріз.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import PropellerDesign
from .polars import Polar, blend_polars, polar_from_table


# --------------------------------------------------------------------------------------
# Таблична геометрія
# --------------------------------------------------------------------------------------

def _split_selig(contour: np.ndarray, xc: np.ndarray):
    """Контур Selig (TE -> верх -> LE -> низ -> TE) -> (y_upper, y_lower) на сітці xc."""
    x, y = contour[:, 0], contour[:, 1]
    i_le = int(np.argmin(x))
    xu, yu = x[: i_le + 1][::-1], y[: i_le + 1][::-1]
    xl, yl = x[i_le:], y[i_le:]
    ou, ol = np.argsort(xu), np.argsort(xl)
    yu_i = np.interp(xc, xu[ou], yu[ou])
    yl_i = np.interp(xc, xl[ol], yl[ol])
    if np.mean(yu_i - yl_i) < 0:       # контур записано в протилежному напрямку
        yu_i, yl_i = yl_i, yu_i
    return yu_i, yl_i


@dataclass
class TabulatedDesign(PropellerDesign):
    """Лопать, задана таблицями (як у базі FLOWUnsteady), з полярами перерізів."""

    radius_m: float = 0.0
    chord_tab: np.ndarray | None = None      # (n,2): r/R, c/R
    beta_tab: np.ndarray | None = None       # (n,2): r/R, град
    le_x_tab: np.ndarray | None = None       # (n,2): r/R, LE попереду осі / R
    le_z_tab: np.ndarray | None = None       # (n,2): r/R, висота LE / R
    sections: list = field(default_factory=list)   # [(r/R, contour (m,2), Polar)]

    @property
    def radius(self) -> float:
        return self.radius_m

    def chord_ratio(self, x):
        return np.interp(x, self.chord_tab[:, 0], self.chord_tab[:, 1])

    def beta(self, r):
        x = np.asarray(r, float) / self.radius
        return np.deg2rad(np.interp(x, self.beta_tab[:, 0], self.beta_tab[:, 1]))

    def sweep_ratio(self, x):
        # зсув 1/4 хорди НАЗАД від радіальної осі (угода propnoise)
        x = np.asarray(x, float)
        c = self.chord_ratio(x)
        b = self.beta(x * self.radius)
        return 0.25 * c * np.cos(b) - np.interp(x, self.le_x_tab[:, 0], self.le_x_tab[:, 1])

    def rake_ratio(self, x):
        x = np.asarray(x, float)
        c = self.chord_ratio(x)
        b = self.beta(x * self.radius)
        return np.interp(x, self.le_z_tab[:, 0], self.le_z_tab[:, 1]) - 0.25 * c * np.sin(b)

    def _bracket(self, x):
        xs = np.array([s[0] for s in self.sections])
        if x <= xs[0]:
            return 0, 0, 0.0
        if x >= xs[-1]:
            return len(xs) - 1, len(xs) - 1, 0.0
        j = int(np.searchsorted(xs, x)) - 1
        return j, j + 1, (x - xs[j]) / (xs[j + 1] - xs[j])

    def section_profile(self, x, n_chord, te_thickness):
        xc = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n_chord + 1)))
        i, j, w = self._bracket(float(x))
        u1, l1 = _split_selig(self.sections[i][1], xc)
        u2, l2 = _split_selig(self.sections[j][1], xc)
        return xc, (1 - w) * u1 + w * u2, (1 - w) * l1 + w * l2

    def thickness_ratio(self, x):
        xc = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 81)))
        t = np.array([np.max(np.subtract(*_split_selig(s[1], xc))) for s in self.sections])
        return np.interp(x, [s[0] for s in self.sections], t)

    def polar_at(self, x) -> Polar:
        i, j, w = self._bracket(float(x))
        p1, p2 = self.sections[i][2], self.sections[j][2]
        return p1 if (i == j or w == 0) else blend_polars(p1, p2, w)


# --------------------------------------------------------------------------------------
# Читання / запис бази FLOWUnsteady
# --------------------------------------------------------------------------------------

def _read_table(path: Path) -> np.ndarray:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    return np.array([[float(v) for v in r[:2]] for r in rows[1:] if r and r[0].strip()])


def _read_props(path: Path) -> dict:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    return {r[0].strip(): r[1].strip() for r in rows[1:] if len(r) >= 2}


def _read_contour(path: Path) -> np.ndarray:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    return np.array([[float(r[0]), float(r[1])] for r in rows[1:] if r and r[0].strip()])


def _read_polar(path: Path) -> Polar:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    d = np.array([[float(v) for v in r[:3]] for r in rows[1:] if r and r[0].strip()])
    return polar_from_table(d[:, 0], d[:, 1], d[:, 2], label=path.name)


def load_database(rotor_file: str, data_path: str | Path, te_thickness_mm: float = 0.3,
                  te_angle_deg: float = 16.0, tip_shape: str = "round") -> TabulatedDesign:
    """Прочитати ротор з бази FLOWUnsteady (rotors/<rotor_file>, airfoils/...)."""
    data_path = Path(data_path)
    rp = data_path / "rotors"
    props = _read_props(rp / rotor_file)
    Rtip, Rhub, B = float(props["Rtip"]), float(props["Rhub"]), int(float(props["B"]))
    blade = _read_props(rp / props["blade"])
    chord = _read_table(rp / blade["chorddist"])
    beta = _read_table(rp / blade["pitchdist"])
    lex = _read_table(rp / blade["sweepdist"])
    lez = _read_table(rp / blade["heightdist"])
    with open(rp / blade["airfoil_files"], newline="") as fh:
        rows = [r for r in list(csv.reader(fh))[1:] if r and r[0].strip()]
    hub = Rhub / Rtip
    sections = []
    for pos, cont, pol in rows:
        x = hub + float(pos) * (1 - hub)
        sections.append((x, _read_contour(data_path / "airfoils" / cont.strip()),
                         _read_polar(data_path / "airfoils" / pol.strip())))
    sections.sort(key=lambda s: s[0])
    name = Path(rotor_file).stem
    return TabulatedDesign(name=name, diameter_in=2 * Rtip / 0.0254, pitch_in=0.0, n_blades=B,
                           hub_ratio=hub, camber=0.0, te_thickness_mm=te_thickness_mm,
                           te_angle_deg=te_angle_deg, tip_shape=tip_shape, radius_m=Rtip,
                           chord_tab=chord, beta_tab=beta, le_x_tab=lex, le_z_tab=lez, sections=sections)


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.encode("ascii", "ignore").decode()).strip("_")
    return s or "rotor"


def export_database(design: PropellerDesign, out_dir: str | Path, rpm: float, air=None,
                    n_stations: int = 30, n_sections: int = 10, alpha_range=(-20.0, 25.0, 1.0),
                    n_crit: float = 9.0, name: str | None = None) -> str:
    """Записати лопать у формат бази FLOWUnsteady. Повертає ім'я rotor-файлу.

    Поляри рахуються NeuralFoil при числі Re, яке BEMT рівня 1 дає на цьому радіусі при `rpm`
    (FLOWUnsteady використовує одне Re на переріз).
    """
    import neuralfoil as nf

    from . import bemt as _bemt
    from .atmosphere import Air
    from .polars import polars_for_blade

    air = air or Air()
    out = Path(out_dir)
    (out / "rotors").mkdir(parents=True, exist_ok=True)
    (out / "airfoils").mkdir(parents=True, exist_ok=True)
    nm = name or slug(design.name)
    R = design.radius
    h = design.hub_ratio

    # робочі числа Re за рівнем 1
    blade = design.discretize(30)
    res = _bemt.solve(blade, polars_for_blade(blade), rpm, air=air)
    x_el = blade.r / R

    x = h + (1 - h) * (1 - np.cos(np.linspace(0, np.pi / 2, n_stations)))  # згущення до кінця
    x[-1] = 1.0
    c = design.chord_ratio(x)
    b = design.beta(x * R)
    le_x = 0.25 * c * np.cos(b) - design.sweep_ratio(x)
    le_z = design.rake_ratio(x) + 0.25 * c * np.sin(b)

    def write(fn, header, cols):
        with open(out / "rotors" / fn, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for row in zip(*cols):
                w.writerow([f"{v:.8g}" for v in row])

    write(f"{nm}_chorddist.csv", ["r/R", "c/R"], [x, c])
    write(f"{nm}_pitchdist.csv", ["r/R", "twist (deg)"], [x, np.rad2deg(b)])
    write(f"{nm}_sweepdist.csv", ["r/R", "y/R (LE position ahead of radial axis)"], [x, le_x])
    write(f"{nm}_heightdist.csv", ["r/R", "z/R (LE height above plane of rotation)"], [x, le_z])

    pos = np.linspace(0, 1, n_sections)
    alphas = np.arange(alpha_range[0], alpha_range[1] + 1e-9, alpha_range[2])
    rows = []
    for k, p in enumerate(pos):
        xr = h + p * (1 - h)
        re_k = float(np.interp(xr, x_el, res.re))
        te = min(design.te_thickness_mm * 1e-3 / max(design.chord_ratio(xr) * R, 1e-6),
                 0.5 * float(design.thickness_ratio(xr)))
        xc, yu, yl = design.section_profile(xr, 60, te)
        coords = np.vstack([np.c_[xc[::-1], yu[::-1]], np.c_[xc[1:], yl[1:]]])
        cname = f"{nm}-sec{k + 1}.csv"
        with open(out / "airfoils" / cname, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["x/c", "y/c"])
            for xv, yv in coords:
                w.writerow([f"{xv:.8g}", f"{yv:.8g}"])
        # поляри — для гострої задньої кромки, як у рівні 1 (товщина TE враховується лише в BPM),
        # щоб порівняння рівнів 1 і 2 було на однакових профілях
        xs, yus, yls = design.section_profile(xr, 60, 0.0)
        coords_sharp = np.vstack([np.c_[xs[::-1], yus[::-1]], np.c_[xs[1:], yls[1:]]])
        r_ = nf.get_aero_from_coordinates(coordinates=coords_sharp, alpha=alphas, Re=np.full_like(alphas, re_k),
                                          n_crit=n_crit, model_size="large")
        pname = f"{nm}-sec{k + 1}-Re{int(round(re_k))}.csv"
        with open(out / "airfoils" / pname, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Alpha", "Cl", "Cd", "Cm"])
            for a, cl, cd, cm in zip(alphas, r_["CL"], r_["CD"], r_["CM"]):
                w.writerow([f"{a:.6g}", f"{cl:.6g}", f"{max(cd, 1e-3):.6g}", f"{cm:.6g}"])
        rows.append((p, cname, pname))
    with open(out / "rotors" / f"{nm}_airfoils.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["r/R", "Contour file", "Aero file"])
        for p, cn, pn in rows:
            w.writerow([f"{p:.6g}", cn, pn])
    with open(out / "rotors" / f"{nm}_blade.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["property", "file", "description"])
        w.writerow(["chorddist", f"{nm}_chorddist.csv", "Chord distribution"])
        w.writerow(["pitchdist", f"{nm}_pitchdist.csv", "Pitch distribution"])
        w.writerow(["sweepdist", f"{nm}_sweepdist.csv", "LE sweep distribution"])
        w.writerow(["heightdist", f"{nm}_heightdist.csv", "LE height distribution"])
        w.writerow(["airfoil_files", f"{nm}_airfoils.csv", "Airfoil distribution"])
        w.writerow(["spl_k", "3", "Spline order"])
        w.writerow(["spl_s", "1.0e-8", "Spline smoothing"])
    with open(out / "rotors" / f"{nm}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["property", "file", "description"])
        w.writerow(["Rtip", f"{R:.8g}", "(m) Radius of blade tip"])
        w.writerow(["Rhub", f"{h * R:.8g}", "(m) Radius of hub"])
        w.writerow(["B", str(design.n_blades), "Number of blades"])
        w.writerow(["blade", f"{nm}_blade.csv", "Blade file"])
    return f"{nm}.csv"


def blade_azimuth_warning(design: PropellerDesign) -> str | None:
    """FLOWUnsteady розставляє лопаті рівномірно: нерівні азимути ("ножиці") не підтримуються."""
    if design.blade_azimuths_deg is None:
        return None
    eq = np.allclose(np.sort(np.mod(design.azimuths, 2 * math.pi)),
                     2 * math.pi * np.arange(design.n_blades) / design.n_blades)
    return None if eq else "FLOWUnsteady.Rotor підтримує лише рівномірне розташування лопатей"
