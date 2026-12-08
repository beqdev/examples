"""Властивості повітря."""
from __future__ import annotations

from dataclasses import dataclass
import math

P_REF = 20e-6  # Па, опорний тиск для дБ SPL


@dataclass(frozen=True)
class Air:
    rho: float = 1.225     # кг/м^3
    c0: float = 340.3      # м/с
    nu: float = 1.46e-5    # м^2/с, кінематична в'язкість

    @classmethod
    def isa(cls, altitude_m: float = 0.0, delta_t: float = 0.0) -> "Air":
        """Стандартна атмосфера (тропосфера) з поправкою температури delta_t, K."""
        t_isa = 288.15 - 0.0065 * altitude_m
        p = 101325.0 * (t_isa / 288.15) ** 5.2559
        t = t_isa + delta_t
        rho = p / (287.05 * t)
        c0 = math.sqrt(1.4 * 287.05 * t)
        mu = 1.458e-6 * t ** 1.5 / (t + 110.4)  # Сазерленд
        return cls(rho=rho, c0=c0, nu=mu / rho)
