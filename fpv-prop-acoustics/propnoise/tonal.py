"""Тональний шум у часовій області: формулювання Фарассата 1A (FW-H без квадрупольного члена).

* Шум навантаження: компактні диполі в точці 1/4 хорди кожного елемента (сили з BEMT).
* Шум товщини: інтеграл по реальній поверхні лопаті (панелі), не компактний.

Обертання жорстке і стаціонарне (висіння / осьовий режим без набігання), тому сигнал
періодичний з періодом одного оберту. Розрахунок ведеться в часі джерела tau,
час приймача t = tau + r(tau)/c0, потім перевибірка на рівномірну сітку t.

Нерівномірний кут між лопатями, стріловидність і винос (rake) враховуються природно:
кожне джерело має свою фазу та положення.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atmosphere import Air, P_REF


@dataclass
class LoadingSources:
    """Компактні джерела навантаження в системі лопаті з азимутом 0."""

    pos: np.ndarray        # (n, 3) положення, м
    force: np.ndarray      # (n, 3) сила, з якою лопать діє на ПОВІТРЯ, Н


@dataclass
class ThicknessPanels:
    """Панелі поверхні лопаті з азимутом 0."""

    pos: np.ndarray        # (n, 3) центри панелей
    normal_area: np.ndarray  # (n, 3) зовнішня нормаль * площа, м^2


@dataclass
class TonalResult:
    observer: np.ndarray
    rpm: float
    t: np.ndarray
    p_thickness: np.ndarray
    p_loading: np.ndarray
    harmonics: np.ndarray       # номери гармонік частоти обертання вала
    freqs: np.ndarray
    spl_thickness: np.ndarray
    spl_loading: np.ndarray
    spl_total: np.ndarray

    @property
    def p_total(self) -> np.ndarray:
        return self.p_thickness + self.p_loading

    @property
    def shaft_freq(self) -> float:
        return self.rpm / 60.0


def _rot_z(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _kinematics(pos0, omega, tau, c0):
    """Положення/швидкість/прискорення точок (n,3) при обертанні навколо z. Повертає (y, M, Mdot) форми (n, nt, 3)."""
    ang = omega * tau[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x0, y0, z0 = pos0[:, 0:1], pos0[:, 1:2], pos0[:, 2:3]
    shape = (pos0.shape[0], tau.size)
    y = np.stack([x0 * c - y0 * s, x0 * s + y0 * c, np.broadcast_to(z0, shape)], axis=-1)
    zero = np.zeros(shape)
    v = np.stack([-omega * y[..., 1], omega * y[..., 0], zero], axis=-1)
    a = np.stack([-omega ** 2 * y[..., 0], -omega ** 2 * y[..., 1], zero], axis=-1)
    return y, v / c0, a / c0


def _rotate_vectors(vec0, omega, tau):
    ang = omega * tau[None, :]
    c, s = np.cos(ang), np.sin(ang)
    vx, vy, vz = vec0[:, 0:1], vec0[:, 1:2], vec0[:, 2:3]
    return np.stack([vx * c - vy * s, vx * s + vy * c, np.broadcast_to(vz, (vec0.shape[0], tau.size))], axis=-1)


def _to_observer_time(p_src, t_obs, period, n_out, t0):
    """Перевибірка сигналів кожного джерела на рівномірну сітку часу приймача та сумування."""
    t_grid = t0 + np.arange(n_out) * period / n_out
    out = np.zeros(n_out)
    for i in range(p_src.shape[0]):
        out += np.interp(t_grid, t_obs[i], p_src[i], period=period)
    return t_grid, out


def farassat_loading(y, v, a, l, ld, tau, x_obs, c0):
    """Формулювання 1A для компактних диполів у загальному вигляді (рух і сила довільні).

    y, v, a — положення, швидкість, прискорення джерел; l — сила, з якою джерело діє на повітря,
    ld — її похідна за часом джерела. Масиви (n, nt, 3), tau — (nt,).
    Повертає (p, t_obs) форми (n, nt): тиск у момент приймача t_obs = tau + r/c0.
    """
    M, Md = v / c0, a / c0
    rv = x_obs[None, None, :] - y
    r = np.linalg.norm(rv, axis=-1)
    rh = rv / r[..., None]
    Mr = np.sum(M * rh, axis=-1)
    M2 = np.sum(M * M, axis=-1)
    Mdr = np.sum(Md * rh, axis=-1)
    lr = np.sum(l * rh, axis=-1)
    lM = np.sum(l * M, axis=-1)
    ldr = np.sum(ld * rh, axis=-1)
    om = 1.0 - Mr
    p = (ldr / (c0 * r * om ** 2)
         + (lr - lM) / (r ** 2 * om ** 2)
         + lr * (r * Mdr + c0 * (Mr - M2)) / (c0 * r ** 2 * om ** 3)) / (4 * np.pi)
    return p, tau[None, :] + r / c0


def _loading_pressure(src: LoadingSources, omega, tau, x_obs, air: Air):
    y, M, Md = _kinematics(src.pos, omega, tau, air.c0)
    l = _rotate_vectors(src.force, omega, tau)
    # dl/dtau = Omega x l
    ld = np.stack([-omega * l[..., 1], omega * l[..., 0], np.zeros_like(l[..., 0])], axis=-1)
    return farassat_loading(y, M * air.c0, Md * air.c0, l, ld, tau, x_obs, air.c0)


def _thickness_pressure(pan: ThicknessPanels, omega, tau, x_obs, air: Air, chunk: int = 4000):
    ps, ts = [], []
    for k in range(0, pan.pos.shape[0], chunk):
        pos = pan.pos[k:k + chunk]
        nA = pan.normal_area[k:k + chunk]
        dS = np.linalg.norm(nA, axis=1)
        n0 = nA / dS[:, None]
        y, M, Md = _kinematics(pos, omega, tau, air.c0)
        n = _rotate_vectors(n0, omega, tau)
        ndot = np.stack([-omega * n[..., 1], omega * n[..., 0], np.zeros_like(n[..., 0])], axis=-1)
        c0 = air.c0
        v = M * c0
        vdot = Md * c0
        vn = np.sum(v * n, axis=-1)
        vdn = np.sum(vdot * n, axis=-1) + np.sum(v * ndot, axis=-1)
        rv = x_obs[None, None, :] - y
        r = np.linalg.norm(rv, axis=-1)
        rh = rv / r[..., None]
        Mr = np.sum(M * rh, axis=-1)
        M2 = np.sum(M * M, axis=-1)
        Mdr = np.sum(Md * rh, axis=-1)
        om = 1.0 - Mr
        rho = air.rho
        p = (rho * vdn / (r * om ** 2) + rho * vn * (r * Mdr + c0 * (Mr - M2)) / (r ** 2 * om ** 3)) / (4 * np.pi)
        ps.append(p * dS[:, None])
        ts.append(tau[None, :] + r / c0)
    return np.vstack(ps), np.vstack(ts)


def _replicate(pos, vecs, azimuths):
    P, V = [], []
    for psi in azimuths:
        Rm = _rot_z(psi)
        P.append(pos @ Rm.T)
        V.append(vecs @ Rm.T)
    return np.vstack(P), np.vstack(V)


def rotor_tonal_noise(loading: LoadingSources | None, panels: ThicknessPanels | None, azimuths, rpm: float,
                      observer, air: Air | None = None, n_time: int = 1024, n_harmonics: int | None = None) -> TonalResult:
    """Тональний тиск у точці observer (м) від усіх лопатей.

    loading / panels задаються для лопаті з азимутом 0 і копіюються на кожен азимут з `azimuths` (рад).
    """
    air = air or Air()
    x_obs = np.asarray(observer, dtype=float)
    omega = rpm * 2 * np.pi / 60.0
    period = 2 * np.pi / omega
    tau = np.arange(n_time) * period / n_time
    t0 = np.linalg.norm(x_obs) / air.c0

    p_load = np.zeros(n_time)
    p_thick = np.zeros(n_time)
    t_grid = t0 + np.arange(n_time) * period / n_time
    if loading is not None:
        pos, f = _replicate(loading.pos, loading.force, azimuths)
        p, tt = _loading_pressure(LoadingSources(pos, f), omega, tau, x_obs, air)
        t_grid, p_load = _to_observer_time(p, tt, period, n_time, t0)
    if panels is not None:
        pos, nA = _replicate(panels.pos, panels.normal_area, azimuths)
        p, tt = _thickness_pressure(ThicknessPanels(pos, nA), omega, tau, x_obs, air)
        t_grid, p_thick = _to_observer_time(p, tt, period, n_time, t0)

    nh = n_harmonics or n_time // 4
    h = np.arange(1, nh + 1)

    def spl(sig):
        X = np.fft.rfft(sig) / n_time
        amp = 2 * np.abs(X[1:nh + 1])
        with np.errstate(divide="ignore"):
            return 20 * np.log10(np.maximum(amp / np.sqrt(2), 1e-30) / P_REF)

    return TonalResult(x_obs, rpm, t_grid, p_thick, p_load, h, h * rpm / 60.0,
                       spl(p_thick), spl(p_load), spl(p_thick + p_load))


# ---------- побудова джерел із геометрії та BEMT ----------

def loading_from_bemt(res) -> LoadingSources:
    """Сили на повітря для лопаті з азимутом 0: -T вздовж z, +Q/r вздовж напрямку обертання (+y)."""
    b = res.blade
    pos = b.quarter_chord_points()
    T = res.dT * b.dr
    Fq = res.dQ / b.r * b.dr
    force = np.c_[np.zeros_like(T), Fq, -T]
    return LoadingSources(pos, force)


def panels_from_blade(blade, n_chord: int = 16) -> ThicknessPanels:
    """Панелі поверхні між краями елементів (r_edges). Нормалі орієнтуються назовні."""
    sec = blade.section_points(blade.r_edges, n_chord=n_chord)      # (ne, nc, 3)
    sec = np.concatenate([sec, sec[:, :1]], axis=1)                 # замкнути контур: грань затупленої TE
    A = sec[:-1, :-1]
    Bp = sec[1:, :-1]
    C = sec[1:, 1:]
    D = sec[:-1, 1:]
    centers = 0.25 * (A + Bp + C + D)
    nA = 0.5 * np.cross(C - A, D - Bp)
    # Обхід контуру однаковий для всіх перерізів, тож орієнтація панелей узгоджена.
    # Загальний знак: за теоремою про дивергенцію sum(x . n dS) = 3V > 0 для зовнішніх нормалей.
    if np.sum(centers * nA) < 0:
        nA = -nA
    centers, nA = centers.reshape(-1, 3), nA.reshape(-1, 3)
    keep = np.linalg.norm(nA, axis=1) > 1e-14          # вироджені грані (гостра TE) не потрібні
    return ThicknessPanels(centers[keep], nA[keep])
