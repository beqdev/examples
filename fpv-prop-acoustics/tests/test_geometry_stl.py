from collections import Counter

import numpy as np

from propnoise import PropellerDesign
from propnoise.stl import blade_triangles, propeller_triangles


def test_helical_pitch():
    d = PropellerDesign("p", 5.0, 4.3, 3)
    r = np.array([0.03, 0.05])
    assert np.allclose(d.beta(r), np.arctan(4.3 * 0.0254 / (2 * np.pi * r)))


def test_default_azimuths_equal():
    assert np.allclose(PropellerDesign("p", 5, 4, 3).azimuths, np.deg2rad([0, 120, 240]))


def test_blade_mesh_closed_and_positive_volume():
    b = PropellerDesign("p", 5.0, 4.3, 3, sweep_tip=0.1, rake_tip=0.02).discretize(20)
    t = blade_triangles(b)
    v = np.round(t * 1e7).astype(np.int64)
    edges = Counter()
    for tri in v:
        for i in range(3):
            edges[(tuple(tri[i]), tuple(tri[(i + 1) % 3]))] += 1
    assert all(edges.get((b_, a_), 0) == n for (a_, b_), n in edges.items())
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6
    assert vol > 0


def test_mirror_reverses_handedness():
    b = PropellerDesign("p", 5.0, 4.3, 2).discretize(10)
    a = propeller_triangles(b)
    m = propeller_triangles(b, mirror=True)
    assert np.allclose(np.sort(a[..., 1].ravel()), np.sort(-m[..., 1].ravel()))
