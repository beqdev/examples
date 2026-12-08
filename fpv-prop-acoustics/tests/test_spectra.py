import numpy as np

from propnoise.spectra import a_weighting, db_sum, third_octave_centers, tones_to_bands


def test_a_weighting_reference_points():
    # IEC 61672: A(1 кГц)=0, A(100 Гц)=-19.1, A(10 кГц)=-2.5 дБ
    w = a_weighting(np.array([1000.0, 100.0, 10000.0]))
    assert abs(w[0]) < 0.05
    assert abs(w[1] + 19.1) < 0.1
    assert abs(w[2] + 2.5) < 0.1


def test_db_sum_of_equal_levels():
    assert abs(db_sum([60.0, 60.0]) - 63.0103) < 1e-3


def test_third_octave_centers_range():
    c = third_octave_centers(20, 20000)
    assert abs(c[0] - 19.95) < 0.1 and abs(c[-1] - 19953) < 5
    assert c.size == 31


def test_tones_to_bands_energy_conserved():
    c = third_octave_centers()
    f = np.array([1000.0, 1010.0, 5000.0])
    s = np.array([60.0, 60.0, 50.0])
    bands = tones_to_bands(f, s, c)
    assert abs(db_sum(bands[np.isfinite(bands)]) - db_sum(s)) < 1e-9
