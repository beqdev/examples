"""Постобробка рівня 2 (записи FLOWUnsteady) на синтетичних даних з відомою відповіддю."""
import math

import numpy as np
import pytest

from propnoise import Air, analyze
from propnoise.analysis import Observer
from propnoise.designs import DESIGNS
from propnoise.level2 import compute_l2, loading_signal, read_record, synthetic_record
from propnoise.tonal import farassat_loading

AIR = Air()
OBS = [Observer.at(1.0, -45.0), Observer.at(1.2, 30.0, azimuth_deg=70.0)]


@pytest.fixture(scope="module")
def l1():
    return analyze(DESIGNS[3], rpm=20000, observers=OBS, air=AIR)


def _proper_rotation():
    # довільний поворот (det = +1)
    a, b = 0.4, -1.1
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rz @ Rx


@pytest.mark.parametrize("frame,origin", [(None, (0, 0, 0)), ("rot", (0.3, -0.2, 1.5))])
def test_steady_record_reproduces_level1(tmp_path, l1, frame, origin):
    M = _proper_rotation() if frame == "rot" else None
    p = synthetic_record(l1.bemt, tmp_path / "rec.csv", nsteps_per_rev=72, nrevs=3, frame=M, origin=origin)
    rec = read_record(p)
    assert rec.frame["mirrored"] is (frame is None)        # система FLOWUnsteady (x — вісь) дзеркальна
    assert rec.rpm == pytest.approx(20000, rel=1e-6)
    assert rec.thrust.mean() == pytest.approx(l1.bemt.thrust, rel=5e-3)
    assert rec.torque.mean() == pytest.approx(l1.bemt.torque, rel=5e-3)
    assert np.allclose(np.rad2deg(rec.blade_azimuths), [0, 120, 240], atol=1e-6)
    _, res = compute_l2(DESIGNS[3], rec, OBS, AIR)
    for n2, n1 in zip(res, l1.noise):
        _, s2 = n2.total.harmonics(12)
        s1 = n1.tonal.spl_total[:12]
        bpf = slice(2, 12, 3)
        assert np.max(np.abs(s2[bpf] - s1[bpf])) < 0.2
        assert n2.dBA(n2.broadband.total) == pytest.approx(n1.broadband_dBA, abs=0.1)


def test_unsteady_load_creates_shaft_harmonics(tmp_path, l1):
    """Сила однієї лопаті змінюється раз за оберт -> з'являються гармоніки 1P, 2P (не кратні BPF)."""
    omega = l1.bemt.omega
    mod = lambda t, b, r: np.full_like(r, 1.0 + (0.1 * math.sin(omega * t) if b == 0 else 0.0))
    p0 = synthetic_record(l1.bemt, tmp_path / "s.csv", nsteps_per_rev=72, nrevs=3)
    p1 = synthetic_record(l1.bemt, tmp_path / "u.csv", nsteps_per_rev=72, nrevs=3, load_modulation=mod)
    ob = OBS[0].position
    _, s0 = loading_signal(read_record(p0), ob, AIR).harmonics(6)
    _, s1 = loading_signal(read_record(p1), ob, AIR).harmonics(6)
    assert s1[0] > s0[0] + 30       # 1P: нуль у стаціонарному випадку, помітний тон у нестаціонарному
    assert abs(s1[2] - s0[2]) < 1.5  # BPF майже не змінюється


def test_stationary_dipole_matches_analytic():
    """Нерухома осцилююча сила F = F0 sin(w t) z: p = cos(th)/(4 pi) [dF/dt/(c r) + F/r^2] у момент t - r/c."""
    c0, w, F0 = 340.0, 2 * math.pi * 500, 2.0
    tau = np.linspace(0, 0.01, 2001)
    z = np.zeros((1, tau.size, 3))
    l = z.copy()
    ld = z.copy()
    l[..., 2] = F0 * np.sin(w * tau)
    ld[..., 2] = F0 * w * np.cos(w * tau)
    x = np.array([0.6, 0.0, 0.8])            # r = 1, cos(th) = 0.8
    p, t_obs = farassat_loading(z, z, z, l, ld, tau, x, c0)
    ref = 0.8 / (4 * math.pi) * (ld[0, :, 2] / c0 + l[0, :, 2])
    assert np.allclose(t_obs[0], tau + 1.0 / c0)
    # знак: сила на повітря вздовж +z створює стиснення в напрямку +z
    assert np.allclose(p[0], ref)
