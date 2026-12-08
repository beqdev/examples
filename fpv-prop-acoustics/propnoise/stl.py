"""Експорт геометрії пропелера в STL (двійковий, міліметри).

Лопаті та маточина — окремі замкнені тіла, що перекриваються. Більшість слайсерів
об'єднує такі тіла при нарізці, але для друку краще зробити булеве об'єднання в CAD
і додати отвір під вал/кріплення.
"""
from __future__ import annotations

import struct

import numpy as np

from .geometry import BladeGeometry


def _grid_to_tris(grid: np.ndarray) -> np.ndarray:
    """grid (ns, nc, 3) -> трикутники (n, 3, 3) для поверхні між сусідніми перерізами."""
    A = grid[:-1, :-1]
    B = grid[1:, :-1]
    C = grid[1:, 1:]
    D = grid[:-1, 1:]
    t1 = np.stack([A, B, C], axis=-2).reshape(-1, 3, 3)
    t2 = np.stack([A, C, D], axis=-2).reshape(-1, 3, 3)
    return np.vstack([t1, t2])


def _cap(loop: np.ndarray, flip: bool) -> np.ndarray:
    c = loop.mean(axis=0)
    a = loop
    b = np.roll(loop, -1, axis=0)
    tris = np.stack([np.broadcast_to(c, a.shape), a, b], axis=1)
    return tris[:, [0, 2, 1]] if flip else tris


def blade_triangles(blade: BladeGeometry, n_span: int = 40, n_chord: int = 30, root_inset: float = 0.6) -> np.ndarray:
    """Трикутники однієї лопаті з азимутом 0. Корінь заглиблюється в маточину (root_inset * r_hub)."""
    r0 = root_inset * blade.r_hub
    u = np.linspace(0, 1, n_span + 1)
    r = r0 + (blade.R - r0) * np.sin(0.5 * np.pi * u)
    r[-1] = blade.R * 0.9995
    sec = blade.section_points(r, n_chord=n_chord)
    # замкнути контур (останній -> перший), щоб поверхня була без шва
    sec = np.concatenate([sec, sec[:, :1]], axis=1)
    tris = _grid_to_tris(sec)
    tris = np.vstack([tris, _cap(sec[0, :-1], flip=False), _cap(sec[-1, :-1], flip=True)])
    return _orient_outward(tris)


def _orient_outward(tris: np.ndarray) -> np.ndarray:
    """Узгодити орієнтацію: знак об'єму має бути додатним (нормалі назовні)."""
    v = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    return tris[:, [0, 2, 1]] if v < 0 else tris


def hub_triangles(radius: float, z_min: float, z_max: float, n: int = 48) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[radius * np.cos(th), radius * np.sin(th)]
    bot = np.c_[ring, np.full(n, z_min)]
    top = np.c_[ring, np.full(n, z_max)]
    side = _grid_to_tris(np.stack([np.vstack([bot, bot[:1]]), np.vstack([top, top[:1]])]))
    tris = np.vstack([side, _cap(bot, flip=True), _cap(top, flip=False)])
    return _orient_outward(tris)


def propeller_triangles(blade: BladeGeometry, mirror: bool = False, hub_height: float | None = None) -> np.ndarray:
    one = blade_triangles(blade)
    parts = []
    for psi in blade.azimuths:
        c, s = np.cos(psi), np.sin(psi)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        parts.append(one @ Rz.T)
    root = blade.section_points(np.array([blade.r_hub]))[0]
    h = hub_height or max(0.006, 2.0 * np.abs(root[:, 2]).max() + 0.002)
    parts.append(hub_triangles(blade.r_hub, -0.5 * h, 0.5 * h))
    tris = np.vstack(parts)
    if mirror:  # дзеркало y -> -y: протилежний напрямок обертання
        tris = tris * np.array([1.0, -1.0, 1.0])
        tris = tris[:, [0, 2, 1]]
    return tris


def write_stl(path: str, tris: np.ndarray, scale: float = 1000.0, name: str = "propeller") -> None:
    tris = np.asarray(tris, dtype=float) * scale
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    with open(path, "wb") as fh:
        fh.write(name.encode()[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", tris.shape[0]))
        data = np.zeros(tris.shape[0], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        data["n"] = n
        data["v"] = tris
        fh.write(data.tobytes())


def export_propeller(blade: BladeGeometry, path: str, mirror: bool = False) -> int:
    tris = propeller_triangles(blade, mirror=mirror)
    write_stl(path, tris, name=blade.design.name.encode("ascii", "ignore").decode() or "propeller")
    return int(tris.shape[0])
