"""Валідація рівня 1 на DJI 9443 @ 5400 об/хв проти експерименту Zawodny et al. (2016).

    python validation/dji9443_level1.py

Геометрія і поляри — з бази FLOWUnsteady (validation/database), умови — як в експерименті.
Результат: validation/results/dji9443_level1.{md,png}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from propnoise import Air, analyze, zawodny  # noqa: E402
from propnoise.analysis import Observer  # noqa: E402
from propnoise.flowunsteady import load_database  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
AIR = Air(rho=1.071778, c0=342.35, nu=1.85508e-5 / 1.071778)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = zawodny.load()
    d = load_database("DJI9443.csv", ROOT / "validation" / "database")
    angles = np.arange(-67.5, 68, 7.5)
    obs = [Observer.at(zawodny.MIC_DISTANCE, float(a)) for a in angles]
    a = analyze(d, rpm=zawodny.RPM, observers=obs, air=AIR, f_max=40000)
    bpf = zawodny.RPM / 60 * d.n_blades
    tone = lambda n, k: float(n.tonal.spl_total[np.argmin(np.abs(n.tonal.freqs - k * bpf))])
    b1 = np.array([tone(n, 1) for n in a.noise])
    b2 = np.array([tone(n, 2) for n in a.noise])
    dba = np.array([n.total_dBA for n in a.noise])

    out = ROOT / "validation" / "results"
    out.mkdir(exist_ok=True)
    lines = ["# Рівень 1 на DJI 9443, 5400 об/хв: порівняння з Zawodny et al. (2016)", "",
             f"Тяга BEMT: {a.bemt.thrust:.2f} Н, потужність {a.bemt.power:.1f} Вт, CT = {a.bemt.ct:.4f}. "
             "Мікрофони на 1.905 м.", "",
             "| Кут | BPF1 експ. | BPF1 модель | Δ | BPF2 експ. | BPF2 модель | Δ | OASPL(A) експ. | модель | Δ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for ang in (-45, -22.5, 0, 22.5, 45):
        i = int(np.argmin(np.abs(angles - ang)))
        e1, e2, ea = (float(np.interp(ang, *z[k])) for k in ("bpf1", "bpf2", "oaspl_a"))
        lines.append(f"| {ang:+g}° | {e1:.1f} | {b1[i]:.1f} | {b1[i] - e1:+.1f} | {e2:.1f} | {b2[i]:.1f} | "
                     f"{b2[i] - e2:+.1f} | {ea:.1f} | {dba[i]:.1f} | {dba[i] - ea:+.1f} |")
    lines += ["", "BPF1 (основний тон) модель відтворює в межах 1–2 дБ. BPF2 і вище занижені: їх створюють",
              "нестаціонарні навантаження (взаємодія з власним слідом, турбулентність), яких у BEMT немає —",
              "це задача рівня 2 (FLOWUnsteady). Широкосмуговий BPM для малих Re занижений на ~10 дБ(A)."]
    (out / "dji9443_level1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), dpi=150)
    ax = axs[0]
    for k, (y, key, lab) in enumerate([(b1, "bpf1", "BPF1"), (b2, "bpf2", "BPF2")]):
        ax.plot(angles, y, color=SERIES[k], lw=2, label=f"{lab} модель")
        ax.plot(*z[key], color=SERIES[k], lw=0, marker="D", ms=5, mfc="white", label=f"{lab} експеримент")
    ax.plot(angles, dba, color=SERIES[2], lw=2, label="OASPL(A) модель")
    ax.plot(*z["oaspl_a"], color=SERIES[2], lw=0, marker="D", ms=5, mfc="white", label="OASPL(A) експеримент")
    ax.set_xlabel("Кут від площини обертання, ° (− під гвинтом)")
    ax.set_ylabel("SPL, дБ / дБ(A)")
    ax.set_ylim(0, 70)
    ax.set_title("Напрямленість, 1.905 м", color=TEXT, loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax = axs[1]
    i = int(np.argmin(np.abs(angles + 45)))
    n = a.noise[i]
    ax.plot(n.centers, n.total_bands, color=SERIES[0], lw=2, marker="o", ms=3, label="модель: разом")
    ax.plot(n.centers, n.broadband.total, color=SERIES[2], lw=1.5, label="модель: BPM")
    ax.plot(*z["oto"], color=TEXT, lw=0, marker="D", ms=4, label="експеримент")
    ax.set_xscale("log")
    ax.set_ylim(-10, 70)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("SPL у 1/3 октави, дБ")
    ax.set_title("Спектр при −45°", color=TEXT, loc="left")
    ax.legend(frameon=False)
    for ax in axs:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "dji9443_level1.png", bbox_inches="tight")
    print(f"\nЗбережено: {out}")


if __name__ == "__main__":
    main()
