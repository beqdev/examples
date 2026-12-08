"""Експериментальні дані Zawodny, Boyd & Burley (2016) для DJI 9443 при 5400 об/хв.

Оцифровані дані з бази FLOWUnsteady (database/data/zawodny*): мікрофони на 1.905 м,
кут від площини обертання ("-" — під гвинтом). Файли в validation/zawodny2016/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "validation" / "zawodny2016"
MIC_DISTANCE = 1.905
RPM = 5400.0


def _xy(path):
    return np.loadtxt(path, delimiter=",")


def load(data_dir: str | Path | None = None) -> dict:
    """Словник: bpf1/bpf2/oaspl/oaspl_a -> (кути, дБ); oto/narrowband -> (f, дБ) при -45°."""
    d = Path(data_dir) if data_dir else DEFAULT_DIR
    out = {}
    for key, fn in [("bpf1", "zawodny_fig14_topright_exp00.csv"),
                    ("bpf2", "zawodny_fig14_bottomright_exp00.csv"),
                    ("oaspl", "zawodny_fig12_left_5400_00.csv"),
                    ("oaspl_a", "zawodny_fig12_right_5400_00.csv")]:
        a = _xy(d / fn)
        o = np.argsort(a[:, 1])
        out[key] = (a[o, 1], a[o, 0])
    a = _xy(d / "zawodny_dji9443-fig9-OTO-5400.csv")
    out["oto"] = (a[:, 0], a[:, 1])
    a = _xy(d / "zawodny_dji9443_spl_5400_01.csv")
    out["narrowband"] = (a[:, 0], a[:, 1])
    return out
