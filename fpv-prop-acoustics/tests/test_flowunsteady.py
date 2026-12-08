"""Обмін геометрією з FLOWUnsteady: експорт бази -> читання -> той самий результат рівня 1."""
from pathlib import Path

import numpy as np
import pytest

from propnoise import analyze
from propnoise.designs import DESIGNS
from propnoise.flowunsteady import blade_azimuth_warning, export_database, load_database

ROOT = Path(__file__).resolve().parents[1]


def test_export_roundtrip(tmp_path):
    d = DESIGNS[3]
    rpm = 12000.0
    rf = export_database(d, tmp_path, rpm, name="q")
    t = load_database(rf, tmp_path, te_thickness_mm=d.te_thickness_mm)
    x = np.linspace(d.hub_ratio, 1, 15)
    assert np.allclose(t.chord_ratio(x), d.chord_ratio(x), atol=3e-3)   # лінійна інтерполяція 30 станцій
    assert np.allclose(t.beta(x * d.radius), d.beta(x * d.radius), atol=2e-3)
    assert np.allclose(t.sweep_ratio(x), d.sweep_ratio(x), atol=3e-3)
    assert np.allclose(t.rake_ratio(x), d.rake_ratio(x), atol=1e-3)
    a, b = analyze(d, rpm=rpm, observers=[]), analyze(t, rpm=rpm, observers=[])
    assert b.bemt.thrust == pytest.approx(a.bemt.thrust, rel=0.02)
    assert b.bemt.power == pytest.approx(a.bemt.power, rel=0.02)


def test_dji9443_database_reads():
    t = load_database("DJI9443.csv", ROOT / "validation" / "database")
    assert t.n_blades == 2
    assert t.radius == pytest.approx(0.12, abs=0.005)
    a = analyze(t, rpm=5400, observers=[])
    # при 5400 об/хв BEMT дає ~2.4 Н на рівні моря (CT ~ 0.075, як у FLOWUnsteady)
    assert 1.5 < a.bemt.thrust < 5.0


def test_scissor_warning():
    assert blade_azimuth_warning(DESIGNS[5]) is not None
    assert blade_azimuth_warning(DESIGNS[0]) is None
