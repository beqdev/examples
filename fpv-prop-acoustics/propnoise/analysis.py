"""Високорівневий аналіз: геометрія -> BEMT -> тональний + широкосмуговий шум у мікрофонах."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from . import bemt
from .atmosphere import Air
from .broadband import BroadbandResult, rotor_broadband_noise
from .geometry import PropellerDesign
from .polars import polars_for_blade
from .spectra import a_weighting, db_sum, third_octave_centers, tones_to_bands
from .tonal import TonalResult, loading_from_bemt, panels_from_blade, rotor_tonal_noise


@dataclass
class Observer:
    name: str
    position: np.ndarray

    @classmethod
    def at(cls, distance: float, elevation_deg: float, azimuth_deg: float = 0.0, name: str | None = None):
        """elevation: кут від площини гвинта, + вгору (вище площини), - вниз (під гвинтом)."""
        e, a = np.deg2rad(elevation_deg), np.deg2rad(azimuth_deg)
        pos = distance * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        return cls(name or f"{distance:g} м, {elevation_deg:+g}°", pos)


def observers_ring(distance: float = 1.0, elevations_deg=None) -> list[Observer]:
    if elevations_deg is None:
        elevations_deg = np.arange(-90, 91, 15)
    return [Observer.at(distance, float(e)) for e in elevations_deg]


DEFAULT_OBSERVERS = (Observer.at(1.0, -45.0, name="1 м, 45° під гвинтом"),)


@dataclass
class NoiseAtObserver:
    observer: Observer
    tonal: TonalResult
    broadband: BroadbandResult
    centers: np.ndarray

    @property
    def tonal_bands(self) -> np.ndarray:
        f, s = self.tonal.freqs, self.tonal.spl_total
        return tones_to_bands(f, s, self.centers)

    @property
    def total_bands(self) -> np.ndarray:
        return db_sum(np.vstack([self.tonal_bands, self.broadband.total]), axis=0)

    def _overall(self, bands, a=True):
        w = a_weighting(self.centers) if a else 0.0
        return float(db_sum(bands + w))

    @property
    def tonal_dBA(self) -> float:
        m = (self.tonal.freqs >= self.centers[0] * 10 ** -0.05) & (self.tonal.freqs < self.centers[-1] * 10 ** 0.05)
        return float(db_sum(self.tonal.spl_total[m] + a_weighting(self.tonal.freqs[m])))

    @property
    def broadband_dBA(self) -> float:
        return self._overall(self.broadband.total)

    @property
    def total_dBA(self) -> float:
        return float(db_sum([self.tonal_dBA, self.broadband_dBA]))

    @property
    def total_dB(self) -> float:
        return self._overall(self.total_bands, a=False)


@dataclass
class Analysis:
    design: PropellerDesign
    bemt: bemt.BEMTResult
    noise: list[NoiseAtObserver]
    settings: dict = field(default_factory=dict)

    def summary(self, observer_index: int = 0) -> dict:
        s = self.bemt.summary()
        n = self.noise[observer_index]
        s.update({
            "name": self.design.name,
            "bpf_Hz": self.bemt.rpm / 60 * self.design.n_blades,
            "observer": n.observer.name,
            "tonal_dBA": n.tonal_dBA,
            "broadband_dBA": n.broadband_dBA,
            "total_dBA": n.total_dBA,
            "total_dB": n.total_dB,
        })
        return s


def _prepare(design: PropellerDesign, n_elements: int, polar_source: str):
    blade = design.discretize(n_elements)
    pol = polars_for_blade(blade, polar_source)
    return blade, pol


def trim_rpm(design: PropellerDesign, thrust_N: float, air: Air | None = None, polar_source: str = "neuralfoil",
             n_elements: int = 30, v_axial: float = 0.0, rpm_bounds=(1500.0, 80000.0)) -> float:
    """Оберти, при яких гвинт дає задану тягу."""
    air = air or Air()
    blade, pol = _prepare(design, n_elements, polar_source)

    def f(rpm):
        return bemt.solve(blade, pol, rpm, v_axial, air, re_iters=2).thrust - thrust_N

    return float(brentq(f, *rpm_bounds, xtol=1.0, rtol=1e-4))


def analyze(design: PropellerDesign, rpm: float | None = None, thrust_N: float | None = None,
            observers=None, air: Air | None = None, polar_source: str = "neuralfoil", n_elements: int = 30,
            n_chord: int = 16, n_time: int = 1024, trip: str = "heavy", n_azimuth: int = 24,
            v_axial: float = 0.0, f_min: float = 20.0, f_max: float = 20000.0,
            bpm_alpha: str = "geometric") -> Analysis:
    """Повний аналіз. Задайте або rpm, або thrust_N (тоді оберти підбираються автоматично)."""
    air = air or Air()
    if (rpm is None) == (thrust_N is None):
        raise ValueError("задайте рівно одне з rpm або thrust_N")
    if rpm is None:
        rpm = trim_rpm(design, thrust_N, air, polar_source, n_elements, v_axial)
    blade, pol = _prepare(design, n_elements, polar_source)
    res = bemt.solve(blade, pol, rpm, v_axial, air)
    loading = loading_from_bemt(res)
    panels = panels_from_blade(blade, n_chord)
    centers = third_octave_centers(f_min, f_max)
    obs_list = list(observers) if observers is not None else list(DEFAULT_OBSERVERS)
    out = []
    for ob in obs_list:
        ton = rotor_tonal_noise(loading, panels, blade.azimuths, rpm, ob.position, air, n_time)
        bb = rotor_broadband_noise(res, ob.position, centers, air, trip, n_azimuth, alpha_mode=bpm_alpha)
        out.append(NoiseAtObserver(ob, ton, bb, centers))
    return Analysis(design, res, out, dict(polar_source=polar_source, trip=trip, n_elements=n_elements, bpm_alpha=bpm_alpha))
