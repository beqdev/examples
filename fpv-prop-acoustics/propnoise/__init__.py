"""propnoise: швидкий (рівень 1) розрахунок аеродинаміки та шуму пропелерів FPV.

Ланцюжок: геометрія -> поляри профілів (NeuralFoil) -> BEMT -> тональний шум
(Farassat 1A) + широкосмуговий шум (BPM) -> спектри, дБ(A), напрямленість.
"""
from .atmosphere import Air
from .geometry import PropellerDesign, BladeGeometry
from .analysis import analyze, trim_rpm, Observer, observers_ring

__all__ = [
    "Air",
    "PropellerDesign",
    "BladeGeometry",
    "analyze",
    "trim_rpm",
    "Observer",
    "observers_ring",
]
