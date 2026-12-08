"""Перевірка тонального шуму проти аналітичних розв'язків."""
import numpy as np
import pytest
from scipy.special import jv

from propnoise.atmosphere import Air
from propnoise.geometry import PropellerDesign
from propnoise.tonal import LoadingSources, panels_from_blade, rotor_tonal_noise

AIR = Air()


@pytest.mark.parametrize("theta_deg", [30, 60, 90, 120, 150])
def test_loading_noise_matches_gutin(theta_deg):
    """Компактна стаціонарна обертова сила в дальньому полі = формула Гутіна."""
    B, Re, rpm, T, Q = 2, 0.08, 20000.0, 5.0, 0.05
    om = rpm * 2 * np.pi / 60
    src = LoadingSources(np.array([[Re, 0, 0.0]]), np.array([[0, Q / B / Re, -T / B]]))
    d = 20.0
    th = np.deg2rad(theta_deg)  # від осі +z (напрям тяги)
    obs = np.array([d * np.sin(th), 0, d * np.cos(th)])
    res = rotor_tonal_noise(src, None, np.array([0, np.pi]), rpm, obs, AIR, n_time=2048)
    for m in (1, 2, 3):
        n = m * B
        p = (m * B * om / (2 * np.sqrt(2) * np.pi * AIR.c0 * d)) * abs(
            (-T * np.cos(th) + Q * AIR.c0 / (om * Re ** 2)) * jv(n, n * om * Re * np.sin(th) / AIR.c0))
        assert abs(res.spl_loading[n - 1] - 20 * np.log10(p / 20e-6)) < 0.1


def _compact_thickness(vol, r_eff, rpm, obs, azimuths, n=8192):
    """Незалежний розрахунок: p_T = rho/(4 pi) d^2/dt^2 [V / (r (1 - M_r))]."""
    om = rpm * 2 * np.pi / 60
    T = 2 * np.pi / om
    tau = np.arange(n) * T / n
    tg = np.arange(n) * T / n + np.linalg.norm(obs) / AIR.c0
    tot = np.zeros(n)
    for psi in azimuths:
        ang = om * tau + psi
        y = np.c_[r_eff * np.cos(ang), r_eff * np.sin(ang), 0 * ang]
        v = np.c_[-om * y[:, 1], om * y[:, 0], 0 * ang]
        rv = obs - y
        r = np.linalg.norm(rv, axis=1)
        mr = np.sum(v * rv, 1) / r / AIR.c0
        g = np.gradient(vol / (r * (1 - mr)), tau, edge_order=2) / (1 - mr)
        h = np.gradient(g, tau, edge_order=2) / (1 - mr)
        tot += np.interp(tg, tau + r / AIR.c0, AIR.rho / (4 * np.pi) * h, period=T)
    X = np.fft.rfft(tot) / n
    return 20 * np.log10(2 * np.abs(X) / np.sqrt(2) / 20e-6)


@pytest.mark.parametrize("elev", [0.0, 30.0])
def test_thickness_noise_matches_compact_limit(elev):
    d = PropellerDesign("t", 5.0, 4.0, 2, hub_ratio=0.78, chord_root=0.03, chord_max=0.03, chord_tip=0.03,
                        x_chord_max=0.8, camber=0.0, thickness_root=0.12, thickness_tip=0.12,
                        te_thickness_mm=0.0, beta_max_deg=0.0)
    b = d.discretize(4)
    pan = panels_from_blade(b, n_chord=30)
    vol = np.sum(b.section_area() * b.dr)
    r_eff = np.sum(b.section_area() * b.dr * b.r) / vol
    e = np.deg2rad(elev)
    obs = np.array([20 * np.cos(e), 0, 20 * np.sin(e)])
    res = rotor_tonal_noise(None, pan, b.azimuths, 30000.0, obs, AIR, n_time=2048)
    ref = _compact_thickness(vol, r_eff, 30000.0, obs, b.azimuths)
    assert abs(res.spl_thickness[1] - ref[2]) < 0.3   # 1-ша гармоніка BPF


def test_equal_spacing_cancels_non_bpf_harmonics():
    b = PropellerDesign("eq", 5.0, 4.3, 4).discretize(10)
    src = LoadingSources(b.quarter_chord_points(), np.tile([0.0, 0.2, -0.5], (b.r.size, 1)))
    res = rotor_tonal_noise(src, None, b.azimuths, 15000.0, [0.7, 0, -0.7], AIR)
    assert res.spl_loading[3] - res.spl_loading[0] > 100  # тільки кратні 4 гармоніки


def test_unequal_spacing_spreads_tones():
    d = PropellerDesign("sc", 5.0, 4.3, 4, blade_azimuths_deg=[0, 55, 180, 235])
    b = d.discretize(10)
    src = LoadingSources(b.quarter_chord_points(), np.tile([0.0, 0.2, -0.5], (b.r.size, 1)))
    res = rotor_tonal_noise(src, None, b.azimuths, 15000.0, [0.7, 0, -0.7], AIR)
    # з'являються гармоніки 2, 6 ..., яких немає при рівному кроці
    assert res.spl_loading[1] > 0


def test_panels_closed_for_cambered_thin_sections():
    """Сума n*dS по замкненій поверхні ~ 0 (раніше ламалось для тонких вигнутих профілів)."""
    d = PropellerDesign("c", 5.0, 4.3, 3, camber=0.06, thickness_root=0.07, thickness_tip=0.05)
    b = d.discretize(20)
    pan = panels_from_blade(b, n_chord=16)
    total = np.abs(pan.normal_area.sum(axis=0))
    planform = np.sum(b.chord * b.dr)
    assert total[1] < 0.01 * planform and total[2] < 0.01 * planform
    # x-компонента — лише незакриті торці (корінь/кінець)
    vol = np.sum(b.section_area() * b.dr)
    assert np.sum(pan.pos * pan.normal_area) > 2.0 * vol
