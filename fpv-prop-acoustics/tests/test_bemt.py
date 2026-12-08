import numpy as np
import pytest

from propnoise import PropellerDesign, analyze, trim_rpm
from propnoise.bemt import solve
from propnoise.polars import polars_for_blade, thin_airfoil_zero_lift


@pytest.fixture(scope="module")
def base():
    d = PropellerDesign("base", 5.0, 4.3, 3)
    b = d.discretize(30)
    return d, b, polars_for_blade(b, "neuralfoil")


def test_momentum_balance(base):
    _, b, pol = base
    res = solve(b, pol, 20000.0)
    # імпульсна теорія кільця: dT = 4 pi r rho F Ua vi (V=0 -> Ua = vi)
    ua = res.W * np.sin(res.phi)
    dT_mom = 4 * np.pi * b.r * res.air.rho * res.F * ua * ua / b.n_blades
    m = res.F > 0.05
    assert np.allclose(res.dT[m], dT_mom[m], rtol=1e-3, atol=1e-3)


def test_realistic_5inch_numbers(base):
    _, b, pol = base
    res = solve(b, pol, 30000.0)
    # типовий 5x4.3x3 на ~30k об/хв: ~1.3-1.8 кгс, механічна потужність ~400-700 Вт
    assert 13.0 < res.thrust < 18.0
    assert 350 < res.power < 750
    assert 0.45 < res.figure_of_merit < 0.75


def test_thrust_scales_with_rpm_squared(base):
    _, b, pol = base
    t1 = solve(b, pol, 15000.0).thrust
    t2 = solve(b, pol, 30000.0).thrust
    assert 3.4 < t2 / t1 < 5.0


def test_trim_hits_target(base):
    d, b, pol = base
    rpm = trim_rpm(d, 3.0)
    assert abs(solve(b, pol, rpm).thrust - 3.0) / 3.0 < 0.01


def test_thin_airfoil_zero_lift_naca2412():
    assert abs(np.rad2deg(thin_airfoil_zero_lift(0.02, 0.4)) + 2.08) < 0.1


def test_analyze_runs_and_is_finite():
    a = analyze(PropellerDesign("x", 5.0, 4.3, 3), rpm=15000.0)
    s = a.summary()
    for k in ("tonal_dBA", "broadband_dBA", "total_dBA"):
        assert np.isfinite(s[k]) and 20 < s[k] < 130
