"""Набір варіантів 5" і 7" пропелерів, які порівнюються в examples/ та експортуються в рівень 2."""
from __future__ import annotations

from .geometry import PropellerDesign

BASE = PropellerDesign("5x4.3x3 базовий", 5.0, 4.3, 3,
                       notes="узагальнена геометрія типового FPV-пропелера, не копія конкретної моделі")

DESIGNS = [
    BASE,
    BASE.with_(name="5x3.5x3 низький крок", pitch_in=3.5),
    BASE.with_(name="5x4x2 широка хорда", pitch_in=4.0, n_blades=2,
               chord_root=0.18, chord_max=0.24, chord_tip=0.11),
    BASE.with_(name="5\" тихий (еліпс+washout+sweep)", planform="elliptic", washout_deg=4.0,
               sweep_tip=0.12, chord_tip=0.05, te_thickness_mm=0.25),
    BASE.with_(name="5\" 4 лопаті, рівний крок", n_blades=4, chord_root=0.13, chord_max=0.16, chord_tip=0.07),
    BASE.with_(name="5\" 4 лопаті, «ножиці» 55°/125°", n_blades=4, chord_root=0.13, chord_max=0.16,
               chord_tip=0.07, blade_azimuths_deg=[0, 55, 180, 235]),
    PropellerDesign("7x3.5x2 (більша рама)", 7.0, 3.5, 2, chord_root=0.13, chord_max=0.16, chord_tip=0.07),
]


def get_design(key: str) -> PropellerDesign:
    """Варіант за номером (0..), точною назвою або її частиною / slug-ом."""
    from .flowunsteady import slug

    if key.isdigit():
        return DESIGNS[int(key)]
    k = key.lower()
    for d in DESIGNS:
        if d.name.lower() == k or slug(d.name).lower() == k:
            return d
    hits = [d for d in DESIGNS if k in d.name.lower() or k in slug(d.name).lower()]
    if len(hits) == 1:
        return hits[0]
    names = "\n  ".join(f"{i}: {d.name}  ({slug(d.name)})" for i, d in enumerate(DESIGNS))
    raise KeyError(f"варіант '{key}' не знайдено або неоднозначний. Доступні:\n  {names}")
