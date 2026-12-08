"""Теорія елементів лопаті з імпульсною теорією (BEMT) з поправками Прандтля.

Невідомий для кожного кільця — кут припливу phi. Для заданого phi:
    W(phi) = Omega*r / (cos phi + sigma' * ct / (4 F sin phi))       (баланс моменту)
    R(phi) = W * (4 F sin^2 phi - sigma' * cn) - 4 F sin phi * V      (баланс тяги)
де sigma' = B c / (2 pi r), cn = Cl cos phi - Cd sin phi, ct = Cl sin phi + Cd cos phi.
Формулювання працює і на висінні (V = 0), і в осьовому польоті (V > 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .atmosphere import Air
from .geometry import BladeGeometry
from .polars import thin_airfoil_zero_lift


@dataclass
class BEMTResult:
    blade: BladeGeometry
    rpm: float
    v_axial: float
    air: Air
    phi: np.ndarray
    alpha: np.ndarray      # рад, кут атаки відносно хорди
    W: np.ndarray          # відносна швидкість, м/с
    cl: np.ndarray
    cd: np.ndarray
    re: np.ndarray
    mach: np.ndarray
    F: np.ndarray
    dT: np.ndarray         # тяга на одиницю довжини, Н/м (одна лопать)
    dQ: np.ndarray         # момент на одиницю довжини, Н*м/м (одна лопать)
    alpha_zl: np.ndarray   # кут нульової підйомної сили перерізів, рад

    @property
    def omega(self) -> float:
        return self.rpm * 2 * np.pi / 60

    @property
    def thrust(self) -> float:
        return float(self.blade.n_blades * np.sum(self.dT * self.blade.dr))

    @property
    def torque(self) -> float:
        return float(self.blade.n_blades * np.sum(self.dQ * self.blade.dr))

    @property
    def power(self) -> float:
        return self.torque * self.omega

    @property
    def ct(self) -> float:
        n = self.rpm / 60
        return self.thrust / (self.air.rho * n ** 2 * (2 * self.blade.R) ** 4)

    @property
    def cp(self) -> float:
        n = self.rpm / 60
        return self.power / (self.air.rho * n ** 3 * (2 * self.blade.R) ** 5)

    @property
    def figure_of_merit(self) -> float:
        A = np.pi * self.blade.R ** 2
        if self.power <= 0 or self.thrust <= 0:
            return float("nan")
        return self.thrust ** 1.5 / (self.power * np.sqrt(2 * self.air.rho * A))

    @property
    def tip_speed(self) -> float:
        return self.omega * self.blade.R

    @property
    def tip_mach(self) -> float:
        return self.tip_speed / self.air.c0

    def summary(self) -> dict:
        return {
            "rpm": self.rpm,
            "thrust_N": self.thrust,
            "thrust_gf": self.thrust / 9.80665 * 1000,
            "torque_Nm": self.torque,
            "power_W": self.power,
            "CT": self.ct,
            "CP": self.cp,
            "FM": self.figure_of_merit,
            "tip_speed_mps": self.tip_speed,
            "tip_mach": self.tip_mach,
            "g_per_W": self.thrust / 9.80665 * 1000 / self.power if self.power > 0 else float("nan"),
        }


def _prandtl(B, r, R, r_hub, phi, use: bool):
    if not use:
        return np.ones_like(phi)
    s = np.maximum(np.abs(np.sin(phi)), 1e-6)
    ft = B / 2.0 * (R - r) / (r * s)
    fh = B / 2.0 * (r - r_hub) / (r_hub * s)
    Ft = 2 / np.pi * np.arccos(np.clip(np.exp(-ft), 0, 1))
    Fh = 2 / np.pi * np.arccos(np.clip(np.exp(-fh), 0, 1))
    return np.maximum(Ft * Fh, 1e-4)


def solve(blade: BladeGeometry, polars, rpm: float, v_axial: float = 0.0, air: Air | None = None,
          tip_loss: bool = True, compressibility: bool = True, n_scan: int = 360, re_iters: int = 3) -> BEMTResult:
    air = air or Air()
    B = blade.n_blades
    omega = rpm * 2 * np.pi / 60
    r, c, beta = blade.r, blade.chord, blade.beta
    sigma = B * c / (2 * np.pi * r)
    n = r.size

    re_est = omega * r * c / air.nu
    mach_est = omega * r / air.c0

    def evaluate(phi, k):
        """Повертає (R, W, cl, cd, F) для елемента k при масиві phi."""
        F = _prandtl(B, r[k], blade.R, blade.r_hub, phi, tip_loss)
        alpha = beta[k] - phi
        cl, cd = polars[k](alpha, np.full_like(phi, re_est[k]))
        if compressibility:
            cl = cl / np.sqrt(1 - min(mach_est[k], 0.8) ** 2)
        cn = cl * np.cos(phi) - cd * np.sin(phi)
        ct = cl * np.sin(phi) + cd * np.cos(phi)
        sphi = np.sin(phi)
        W = omega * r[k] / (np.cos(phi) + sigma[k] * ct / (4 * F * sphi))
        Rres = W * (4 * F * sphi ** 2 - sigma[k] * cn) - 4 * F * sphi * v_axial
        return Rres, W, cl, cd, F

    phi_sol = np.zeros(n)
    for _ in range(re_iters):
        grid = np.linspace(1e-4, np.pi / 2 - 1e-4, n_scan)
        for k in range(n):
            Rg = evaluate(grid, k)[0]
            ok = np.isfinite(Rg)
            idx = np.where(ok[:-1] & ok[1:] & (Rg[:-1] < 0) & (Rg[1:] >= 0))[0]
            if idx.size:
                i = idx[0]
                phi_sol[k] = brentq(lambda ph: float(evaluate(np.array([ph]), k)[0][0]), grid[i], grid[i + 1],
                                    xtol=1e-10)
            else:  # немає зміни знаку — взяти мінімум |R|
                phi_sol[k] = grid[np.nanargmin(np.abs(Rg))]
        # оновити Re і Маха за знайденим W
        W = np.array([evaluate(np.array([phi_sol[k]]), k)[1][0] for k in range(n)])
        re_est = W * c / air.nu
        mach_est = W / air.c0

    Wv, clv, cdv, Fv = (np.zeros(n) for _ in range(4))
    for k in range(n):
        _, W_, cl_, cd_, F_ = evaluate(np.array([phi_sol[k]]), k)
        Wv[k], clv[k], cdv[k], Fv[k] = W_[0], cl_[0], cd_[0], F_[0]

    q = 0.5 * air.rho * Wv ** 2 * c
    dT = q * (clv * np.cos(phi_sol) - cdv * np.sin(phi_sol))
    dQ = q * (clv * np.sin(phi_sol) + cdv * np.cos(phi_sol)) * r
    azl = np.array([thin_airfoil_zero_lift(m, p) for m, p in zip(blade.camber, blade.camber_pos)])
    return BEMTResult(blade, rpm, v_axial, air, phi_sol, beta - phi_sol, Wv, clv, cdv, re_est, mach_est, Fv,
                      dT, dQ, azl)
