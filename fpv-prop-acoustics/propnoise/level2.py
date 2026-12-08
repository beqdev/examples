"""Рівень 2: акустика за навантаженнями з FLOWUnsteady (rVPM + actuator line).

Julia-скрипт ``level2_flowunsteady/run_rotor.jl`` на кожному кроці пише для кожного елемента
кожної лопаті: точки зв'язаного вихору A, B (лінія 1/4 хорди), розподілене навантаження на лопать
(Н/м, глобальна система), відносну швидкість повітря в контрольній точці (з урахуванням
індукції від вихрового сліду), циркуляцію. Формат — ``RECORD_COLUMNS``.

Тут ці записи:
  1. переводяться в систему propnoise (z — напрямок тяги, обертання проти годинникової
     стрілки, якщо дивитися з +z; за потреби система дзеркалиться — акустика від цього не змінюється);
  2. шум навантаження: Farassat 1A з НЕСТАЦІОНАРНИМИ силами (похідна сили в системі лопаті
     через кубічний сплайн за часом) — це те, чого бракує рівню 1 (BPF2+, взаємодія лопатей зі слідом);
  3. шум товщини: панелі реальної поверхні (як у рівні 1, він від навантажень не залежить);
  4. широкосмуговий BPM з кутами атаки та швидкостями, які дав VPM, а не BEMT.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .atmosphere import P_REF, Air
from .broadband import BroadbandResult, rotor_broadband_noise
from .spectra import a_weighting, band_edges, db_sum, third_octave_centers
from .tonal import farassat_loading, panels_from_blade, rotor_tonal_noise

RECORD_COLUMNS = ["step", "t", "rotor", "blade", "elem", "r", "chord", "theta_deg",
                  "ax", "ay", "az", "bx", "by", "bz", "fx", "fy", "fz", "wx", "wy", "wz", "gamma"]


# --------------------------------------------------------------------------------------
# Читання запису
# --------------------------------------------------------------------------------------

@dataclass
class RotorRecord:
    """Навантаження одного ротора по кроках, у системі propnoise."""

    t: np.ndarray            # (nt,) час, с
    psi: np.ndarray          # (nt,) кут повороту лопаті 1 від положення на першому кроці, рад
    omega: float             # рад/с, > 0
    q: np.ndarray            # (nt, ns, 3) точки 1/4 хорди, м
    f_air: np.ndarray        # (nt, ns, 3) сила елемента на ПОВІТРЯ, Н
    W: np.ndarray            # (nt, ns) відносна швидкість у площині перерізу, м/с
    alpha: np.ndarray        # (nt, ns) кут атаки відносно хорди, рад
    gamma: np.ndarray        # (nt, ns) циркуляція, м^2/с
    blade: np.ndarray        # (ns,) номер лопаті 0..B-1
    r: np.ndarray            # (ns,) радіус, м
    dr: np.ndarray           # (ns,) розмах елемента, м
    chord: np.ndarray        # (ns,)
    blade_azimuths: np.ndarray   # (B,) кути лопатей відносно лопаті 1 у напрямку обертання, рад
    frame: dict              # origin, axes (3x3, рядки = орти propnoise у глобальній системі), mirrored

    @property
    def n_blades(self) -> int:
        return int(self.blade_azimuths.size)

    @property
    def rpm(self) -> float:
        return self.omega * 60 / (2 * math.pi)

    @property
    def revs(self) -> np.ndarray:
        """Номер оберту від початку запису."""
        return self.psi / (2 * math.pi)

    @property
    def thrust(self) -> np.ndarray:
        return -np.sum(self.f_air[..., 2], axis=1)

    @property
    def torque(self) -> np.ndarray:
        # момент, яким повітря гальмує ротор, > 0 для пропелера
        return np.sum(self.q[..., 0] * self.f_air[..., 1] - self.q[..., 1] * self.f_air[..., 0], axis=1)

    def window(self, n_revs: float | None) -> slice:
        """Кроки останніх n_revs обертів (None — увесь запис)."""
        if n_revs is None:
            return slice(0, self.t.size)
        t0 = self.t[-1] - n_revs * 2 * math.pi / self.omega
        i0 = int(np.searchsorted(self.t, t0 - 1e-12))
        return slice(i0, self.t.size)


def _read_rows(path: Path) -> np.ndarray:
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = [h.strip() for h in next(rd)]
        idx = [header.index(c) for c in RECORD_COLUMNS]
        data = [[float(row[i]) for i in idx] for row in rd if row and row[0].strip()]
    return np.asarray(data, dtype=float)


def _fit_circle(p2: np.ndarray) -> np.ndarray:
    """Найменші квадрати (Kasa) для точок (n, 2): центр кола."""
    A = np.c_[2 * p2, np.ones(len(p2))]
    b = np.sum(p2 ** 2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[:2]


def read_record(path: str | Path, rotor: int = 1) -> RotorRecord:
    """Прочитати CSV, записаний run_rotor.jl, і перевести в систему propnoise."""
    d = _read_rows(Path(path))
    d = d[d[:, RECORD_COLUMNS.index("rotor")] == rotor]
    if d.size == 0:
        raise ValueError(f"у {path} немає даних ротора {rotor}")
    col = {c: i for i, c in enumerate(RECORD_COLUMNS)}
    steps = np.unique(d[:, col["step"]])
    # сортування: крок -> лопать -> елемент
    order = np.lexsort((d[:, col["elem"]], d[:, col["blade"]], d[:, col["step"]]))
    d = d[order]
    nt = steps.size
    if d.shape[0] % nt:
        raise ValueError("різна кількість елементів на різних кроках")
    ns = d.shape[0] // nt
    D = d.reshape(nt, ns, len(RECORD_COLUMNS))
    if nt < 4:
        raise ValueError("для визначення осі обертання потрібно щонайменше 4 кроки")
    t = D[:, 0, col["t"]]
    A = D[..., [col["ax"], col["ay"], col["az"]]]
    B = D[..., [col["bx"], col["by"], col["bz"]]]
    load = D[..., [col["fx"], col["fy"], col["fz"]]]          # Н/м, сила на лопать
    w = D[..., [col["wx"], col["wy"], col["wz"]]]
    q = 0.5 * (A + B)
    blade_ids = D[0, :, col["blade"]].astype(int)
    ub = np.unique(blade_ids)
    blade = np.searchsorted(ub, blade_ids)
    r_col = D[0, :, col["r"]]
    tip = np.array([int(np.argmax(np.where(blade == b, r_col, -np.inf))) for b in range(ub.size)])

    # --- вісь обертання: нормаль до площини, у якій рухаються кінці лопатей
    pts = q[:, tip].reshape(-1, 3)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    n = vt[2]
    e1 = vt[0]
    e2 = np.cross(n, e1)
    center2 = _fit_circle(np.c_[(pts - c) @ e1, (pts - c) @ e2])
    # початок — центр кола, яке описують кінці лопатей (по осі — на рівні кінця лопаті;
    # зсув на величину rake у кілька мм для мікрофонів на відстані ~1 м неважливий)
    origin = c + center2[0] * e1 + center2[1] * e2

    # --- напрямок тяги: навантаження "DistributedLoad" — сила на ЛОПАТЬ (як у CCBlade)
    seg = np.linalg.norm(B - A, axis=-1)                       # для знака достатньо
    Fz = float(np.sum((load * seg[..., None]) @ n))
    ez = n if Fz > 0 else -n
    # --- орієнтація в площині: x — на кінець лопаті 1 у першому кроці
    v0 = q[0, tip[0]] - origin
    ex = v0 - (v0 @ ez) * ez
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    # --- напрямок обертання
    rel = q[:, tip[0]] - origin
    ang = np.unwrap(np.arctan2(rel @ ey, rel @ ex))
    slope = np.polyfit(t, ang, 1)[0]
    mirrored = slope < 0
    if mirrored:
        ey = -ey
        ang = -ang
    Rm = np.vstack([ex, ey, ez])                                # глобальна -> propnoise

    def tr(v):
        return v @ Rm.T

    qn = tr(q - origin)
    An, Bn = tr(A - origin), tr(B - origin)
    ln = tr(load)
    wn = tr(w)
    omega = float(abs(slope))
    psi = ang - ang[0]

    rA = np.linalg.norm(An[..., :2], axis=-1)
    rB = np.linalg.norm(Bn[..., :2], axis=-1)
    dr = np.mean(np.abs(rB - rA), axis=0)
    r = np.mean(np.linalg.norm(qn[..., :2], axis=-1), axis=0)
    f_air = -ln * dr[None, :, None]

    # --- кінематика перерізу: відносна швидкість без радіальної складової, кут атаки
    er = qn.copy()
    er[..., 2] = 0
    er /= np.linalg.norm(er, axis=-1, keepdims=True)
    et = np.stack([-er[..., 1], er[..., 0], np.zeros_like(er[..., 0])], axis=-1)  # напрямок руху лопаті
    w_t = -np.sum(wn * et, axis=-1)          # зустрічний потік (> 0)
    w_a = -wn[..., 2]                        # потік униз крізь диск (> 0 на висінні)
    W = np.hypot(w_t, w_a)
    phi = np.arctan2(w_a, w_t)
    theta = np.deg2rad(D[..., col["theta_deg"]])
    alpha = theta - phi
    if np.mean(w_a) < 0:
        import warnings

        warnings.warn("середній осьовий потік спрямований угору крізь диск: перевірте знаки запису")

    az = np.array([np.arctan2(qn[0, tip[b], 1], qn[0, tip[b], 0]) % (2 * math.pi) for b in range(ub.size)])
    return RotorRecord(t=t, psi=psi, omega=omega, q=qn, f_air=f_air, W=W, alpha=alpha,
                       gamma=D[..., col["gamma"]], blade=blade, r=r, dr=dr,
                       chord=D[0, :, col["chord"]], blade_azimuths=az,
                       frame=dict(origin=origin, axes=Rm, mirrored=bool(mirrored)))


# --------------------------------------------------------------------------------------
# Шум навантаження з нестаціонарними силами
# --------------------------------------------------------------------------------------

@dataclass
class PressureSignal:
    t: np.ndarray
    p: np.ndarray
    shaft_freq: float
    n_revs: int

    def spectrum(self):
        """Вузькосмуговий спектр: (f, SPL дБ) з кроком shaft_freq / n_revs."""
        n = self.p.size
        X = np.fft.rfft(self.p - self.p.mean()) / n
        amp = 2 * np.abs(X)
        amp[0] = 0.0
        f = np.arange(X.size) * self.shaft_freq / self.n_revs
        with np.errstate(divide="ignore"):
            spl = 20 * np.log10(np.maximum(amp / math.sqrt(2), 1e-30) / P_REF)
        return f, spl

    def harmonics(self, n_harm: int = 40):
        """SPL на гармоніках частоти обертання вала (1..n_harm)."""
        f, spl = self.spectrum()
        k = np.arange(1, n_harm + 1) * self.n_revs
        k = k[k < f.size]
        return f[k], spl[k]

    def dBA(self, f_min: float = 20.0 * 10 ** -0.05, f_max: float = 20000.0 * 10 ** 0.05) -> float:
        """Сумарний рівень дБ(A) з A-зважуванням на частоті кожного бина."""
        f, spl = self.spectrum()
        m = (f >= f_min) & (f < f_max)
        return float(db_sum(spl[m] + a_weighting(f[m])))

    def bands(self, centers: np.ndarray) -> np.ndarray:
        f, spl = self.spectrum()
        lo, hi = band_edges(centers)
        out = np.full(centers.shape, -np.inf)
        for i in range(centers.size):
            m = (f >= lo[i]) & (f < hi[i])
            if np.any(m):
                out[i] = db_sum(spl[m])
        return out


def _rot(psi):
    c, s = np.cos(psi), np.sin(psi)
    return c, s


def loading_signal(rec: RotorRecord, x_obs, air: Air, n_revs: int | None = None, upsample: int = 8) -> PressureSignal:
    """Тиск від навантаження в точці x_obs (система propnoise), останні n_revs обертів запису."""
    x_obs = np.asarray(x_obs, float)
    T = 2 * math.pi / rec.omega
    total_revs = (rec.t[-1] - rec.t[0]) / T
    if n_revs is None:
        n_revs = int(math.floor(total_revs + 1e-6))
    n_revs = int(n_revs)
    if n_revs < 2 or n_revs > total_revs + 1e-6:
        raise ValueError(f"у записі {total_revs:.2f} оберту, потрібно щонайменше 2 і не більше доступних")
    sl = rec.window(n_revs + 0.25)              # невеликий запас для сплайна
    t = rec.t[sl]
    psi_k = rec.psi[sl]
    c, s = _rot(-psi_k)
    f = rec.f_air[sl]
    # сили в системі лопаті (обертаємо назад на psi_k)
    fb = np.stack([c[:, None] * f[..., 0] - s[:, None] * f[..., 1],
                   s[:, None] * f[..., 0] + c[:, None] * f[..., 1], f[..., 2]], axis=-1)
    q = rec.q[sl]
    qb = np.stack([c[:, None] * q[..., 0] - s[:, None] * q[..., 1],
                   s[:, None] * q[..., 0] + c[:, None] * q[..., 1], q[..., 2]], axis=-1).mean(axis=0)
    spl_f = CubicSpline(t, fb, axis=0)
    steps_per_rev = max(int(round(np.sum((t > t[-1] - T)))), 8)
    n_tau = n_revs * steps_per_rev * upsample
    tau = rec.t[-1] - n_revs * T + np.arange(n_tau) * (n_revs * T / n_tau)
    tau = np.r_[tau, rec.t[-1]]
    # кут лопаті: лінійний фіт по кроках вікна (стала частота обертання)
    pfit = np.polyfit(t, psi_k, 1)
    psi = np.polyval(pfit, tau)
    om = rec.omega
    Fb = spl_f(tau)                   # (ntau, ns, 3)
    dFb = spl_f(tau, 1)
    c, s = _rot(psi)

    def rotz(v):
        return np.stack([c[:, None] * v[..., 0] - s[:, None] * v[..., 1],
                         s[:, None] * v[..., 0] + c[:, None] * v[..., 1], v[..., 2]], axis=-1)

    def cross_z(v, w=om):
        return np.stack([-w * v[..., 1], w * v[..., 0], np.zeros_like(v[..., 0])], axis=-1)

    y = rotz(np.broadcast_to(qb, Fb.shape))
    v = cross_z(y)
    a = cross_z(v)
    l = rotz(Fb)
    ld = rotz(dFb) + cross_z(l)
    sw = lambda arr: np.swapaxes(arr, 0, 1)   # (ns, ntau, 3)
    p, t_obs = farassat_loading(sw(y), sw(v), sw(a), sw(l), sw(ld), tau, x_obs, air.c0)
    t_lo, t_hi = float(np.max(t_obs[:, 0])), float(np.min(t_obs[:, -1]))
    n_out_revs = int(math.floor((t_hi - t_lo) / T + 1e-9))
    n_out = n_out_revs * steps_per_rev * upsample
    tg = t_lo + np.arange(n_out) * (n_out_revs * T / n_out)
    out = np.zeros(n_out)
    for i in range(p.shape[0]):
        out += np.interp(tg, t_obs[i], p[i])
    return PressureSignal(tg, out, rec.omega / (2 * math.pi), n_out_revs)


def thickness_signal(design, rec: RotorRecord, x_obs, air: Air, t_grid: np.ndarray,
                     n_elements: int = 30, n_chord: int = 16, n_time: int = 1024) -> np.ndarray:
    """Шум товщини (періодичний) на сітці часу t_grid, у фазі з записом (лопать 1 при psi=0 у t=rec.t[0])."""
    blade = design.discretize(n_elements)
    panels = panels_from_blade(blade, n_chord)
    res = rotor_tonal_noise(None, panels, rec.blade_azimuths, rec.rpm, x_obs, air, n_time)
    T = 2 * math.pi / rec.omega
    # rotor_tonal_noise: лопать 1 з азимутом 0 у tau=0, її кінець (1/4 хорди) — під кутом phi_d.
    # У записі кінець лопаті 1 на куті 0 у момент t[0]  =>  tau = t - t[0] - phi_d / omega
    phi_d = math.atan2(-blade.sweep[-1], blade.r[-1])
    t_shift = rec.t[0] - rec.psi[0] / rec.omega + phi_d / rec.omega
    return np.interp(t_grid - t_shift, res.t, res.p_thickness, period=T)


# --------------------------------------------------------------------------------------
# Широкосмуговий шум з кутами атаки VPM
# --------------------------------------------------------------------------------------

def vpm_section_state(rec: RotorRecord, n_revs: float | None = 2.0):
    """Середні за останні n_revs обертів (r, alpha, W) лопаті, усереднені між лопатями."""
    sl = rec.window(n_revs)
    r_all, a_all, w_all = [], [], []
    for b in range(rec.n_blades):
        m = rec.blade == b
        r_all.append(rec.r[m])
        a_all.append(rec.alpha[sl][:, m].mean(axis=0))
        w_all.append(rec.W[sl][:, m].mean(axis=0))
    r = np.mean(r_all, axis=0)
    return r, np.mean(a_all, axis=0), np.mean(w_all, axis=0)


def vpm_broadband(l1_res, rec: RotorRecord, x_obs, centers, air: Air, trip: str = "heavy",
                  n_revs: float | None = 2.0) -> BroadbandResult:
    """BPM на геометрії рівня 1, але з alpha та W з VPM (інтерполяція по радіусу)."""
    r, alpha, W = vpm_section_state(rec, n_revs)
    o = np.argsort(r)
    rb = l1_res.blade.r
    res = replace(l1_res, alpha=np.interp(rb, r[o], alpha[o]), W=np.interp(rb, r[o], W[o]))
    return rotor_broadband_noise(res, x_obs, centers, air, trip)


# --------------------------------------------------------------------------------------
# Синтетичний запис (для тестів і "сухого" прогону конвеєра без Julia)
# --------------------------------------------------------------------------------------

def synthetic_record(res, path: str | Path, nsteps_per_rev: int = 72, nrevs: float = 4.0,
                     frame: np.ndarray | None = None, origin=(0.0, 0.0, 0.0), rotor: int = 1,
                     load_modulation=None) -> Path:
    """Записати CSV у форматі run_rotor.jl зі стаціонарних навантажень BEMT (рівень 1).

    frame — матриця 3x3: стовпці = орти propnoise (x, y, z) у "глобальній" системі запису
    (за замовчуванням як у FLOWUnsteady: вісь обертання x, тяга в бік -x).
    load_modulation(t, blade, r) -> множник навантаження (для тестів нестаціонарності).
    """
    from .tonal import loading_from_bemt

    b = res.blade
    if frame is None:
        frame = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    M = np.asarray(frame, float)
    o = np.asarray(origin, float)
    src = loading_from_bemt(res)
    qc = b.quarter_chord_points()
    er = np.array([1.0, 0.0, 0.0])
    A0, B0 = qc - 0.5 * b.dr[:, None] * er, qc + 0.5 * b.dr[:, None] * er
    load_blade = -src.force / b.dr[:, None]           # Н/м, на лопать
    w0 = np.c_[np.zeros_like(b.r), -res.W * np.cos(res.phi), -res.W * np.sin(res.phi)]
    n = int(round(nrevs * nsteps_per_rev))
    dt = 2 * math.pi / res.omega / nsteps_per_rev
    path = Path(path)
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(RECORD_COLUMNS)
        for k in range(n + 1):
            t = k * dt
            for bi, az in enumerate(b.azimuths):
                psi = res.omega * t + az
                c, s = math.cos(psi), math.sin(psi)
                Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
                mod = np.ones_like(b.r) if load_modulation is None else load_modulation(t, bi, b.r)
                to_g = lambda v: (v @ Rz.T) @ M.T
                Ag, Bg = to_g(A0) + o, to_g(B0) + o
                Lg = to_g(load_blade * mod[:, None])
                Wg = to_g(w0)
                for j in range(b.r.size):
                    wr.writerow([k, f"{t:.10g}", rotor, bi + 1, j + 1, f"{b.r[j]:.8g}", f"{b.chord[j]:.8g}",
                                 f"{np.rad2deg(b.beta[j]):.8g}", *[f"{v:.9g}" for v in Ag[j]],
                                 *[f"{v:.9g}" for v in Bg[j]], *[f"{v:.9g}" for v in Lg[j]],
                                 *[f"{v:.9g}" for v in Wg[j]],
                                 f"{0.5 * res.W[j] * b.chord[j] * res.cl[j]:.8g}"])
    return path


# --------------------------------------------------------------------------------------
# Повний розрахунок у мікрофонах
# --------------------------------------------------------------------------------------

@dataclass
class L2Noise:
    name: str
    position: np.ndarray
    loading: PressureSignal
    p_thickness: np.ndarray
    broadband: BroadbandResult
    centers: np.ndarray

    @property
    def total(self) -> PressureSignal:
        return replace(self.loading, p=self.loading.p + self.p_thickness)

    @property
    def tonal_bands(self) -> np.ndarray:
        return self.total.bands(self.centers)

    @property
    def total_bands(self) -> np.ndarray:
        return db_sum(np.vstack([self.tonal_bands, self.broadband.total]), axis=0)

    def dBA(self, bands) -> float:
        return float(db_sum(bands + a_weighting(self.centers)))

    @property
    def tonal_dBA(self) -> float:
        lo, hi = band_edges(self.centers)
        return self.total.dBA(lo[0], hi[-1])

    @property
    def broadband_dBA(self) -> float:
        return self.dBA(self.broadband.total)

    @property
    def total_dBA(self) -> float:
        return float(db_sum([self.tonal_dBA, self.broadband_dBA]))


def compute_l2(design, rec: RotorRecord, observers, air: Air, n_revs: int | None = None, trip: str = "heavy",
               f_min: float = 20.0, f_max: float = 20000.0, n_elements: int = 30):
    """Шум рівня 2 у мікрофонах. observers — список propnoise.analysis.Observer."""
    from . import bemt
    from .polars import polars_for_blade

    blade = design.discretize(n_elements)
    l1 = bemt.solve(blade, polars_for_blade(blade), rec.rpm, air=air)
    centers = third_octave_centers(f_min, f_max)
    out = []
    for ob in observers:
        sig = loading_signal(rec, ob.position, air, n_revs)
        pth = thickness_signal(design, rec, ob.position, air, sig.t, n_elements)
        bb = vpm_broadband(l1, rec, ob.position, centers, air, trip)
        out.append(L2Noise(ob.name, ob.position, sig, pth, bb, centers))
    return l1, out
