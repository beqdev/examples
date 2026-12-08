import numpy as np

from propnoise import bpm
from propnoise.spectra import db_sum, third_octave_centers

F = third_octave_centers(100, 20000)
C0, NU = 340.3, 1.46e-5


def _oaspl(U, alpha=0.0):
    p, s, a = bpm.tbl_te(F, alpha, 0.1, U, 0.5, 1.0, np.pi / 2, np.pi / 2, C0, NU)
    return db_sum(np.vstack([p, s, a]))


def test_spectrum_peak_shape_zero_at_center():
    assert abs(bpm._amin(0.0)) < 1e-3 and abs(bpm._amax(0.0)) < 1e-3
    assert abs(bpm._bmin(0.0)) < 1e-3 and abs(bpm._bmax(0.0)) < 1e-3


def test_velocity_scaling_about_fifth_power():
    # подвоєння швидкості: M^5 дає +15 дБ; зменшення K1 і товщини примежового шару з Re знімають 2-4 дБ
    d = _oaspl(80.0) - _oaspl(40.0)
    assert 10.0 < d < 16.0


def test_directivity_zero_downstream():
    assert bpm.directivity_high(0.2, 0.0, np.pi / 2) == 0.0
    assert bpm.directivity_high(0.2, np.pi, np.pi / 2) > 1.5


def test_angle_of_attack_increases_noise():
    assert _oaspl(60.0, 8.0) > _oaspl(60.0, 0.0)


def test_bluntness_grows_with_te_thickness():
    a = bpm.bluntness(F, 3.0, 0.02, 60.0, 0.01, 1.0, np.pi / 2, np.pi / 2, C0, NU, h=0.2e-3, psi_deg=14)
    b = bpm.bluntness(F, 3.0, 0.02, 60.0, 0.01, 1.0, np.pi / 2, np.pi / 2, C0, NU, h=0.8e-3, psi_deg=14)
    assert db_sum(b) > db_sum(a)
