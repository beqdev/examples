"""Порівняння варіантів 5" і 7" пропелерів за однакової тяги (висіння).

Запуск (з каталогу fpv-prop-acoustics):
    python examples/compare_designs.py            # усе: таблиця, графіки, STL
    python examples/compare_designs.py --thrust 2.5 --no-plots

Результати пишуться в results/: summary.md, *.png, stl/*.stl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from propnoise import PropellerDesign, analyze, observers_ring  # noqa: E402
from propnoise.analysis import Observer  # noqa: E402
from propnoise.spectra import a_weighting  # noqa: E402
from propnoise.stl import export_propeller  # noqa: E402

# ---- варіанти ----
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

# Валідована категоріальна палітра (dataviz, світла тема), фіксований порядок
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def fmt(x, d=1):
    return f"{x:.{d}f}"


def run(thrust_N: float, plots: bool, stl: bool):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    main_obs = Observer.at(1.0, -45.0, name="1 м, 45° під гвинтом")
    ring = observers_ring(1.0, np.arange(-90, 91, 15))
    results = []
    for d in DESIGNS:
        a = analyze(d, thrust_N=thrust_N, observers=[main_obs] + ring)
        results.append(a)
        s = a.summary()
        print(f"{s['name']:36s} {s['rpm']:7.0f} об/хв  {s['power_W']:5.1f} Вт  "
              f"тон {s['tonal_dBA']:5.1f}  шир {s['broadband_dBA']:5.1f}  разом {s['total_dBA']:5.1f} дБ(A)")

    # ---- таблиця ----
    base_tot = results[0].summary()["total_dBA"]
    lines = [
        f"# Порівняння за однакової тяги {thrust_N:g} Н ({thrust_N / 9.80665 * 1000:.0f} гс) на гвинт, висіння",
        "",
        "Мікрофон: 1 м від центру гвинта, 45° під площиною обертання. Рівні — дБ(A).",
        "Розрахунок рівня 1 (BEMT + Farassat 1A + BPM): придатний для **порівняння** варіантів, "
        "не для абсолютного прогнозу (див. README, розділ «Обмеження»).",
        "",
        "| Варіант | об/хв | Потужність, Вт | г/Вт | M кінця | BPF, Гц | Тональний | Широкосмуговий | Разом | Δ до бази |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in results:
        s = a.summary()
        lines.append(
            f"| {s['name']} | {s['rpm']:.0f} | {fmt(s['power_W'])} | {fmt(s['g_per_W'], 2)} | {fmt(s['tip_mach'], 2)} | "
            f"{s['bpf_Hz']:.0f} | {fmt(s['tonal_dBA'])} | {fmt(s['broadband_dBA'])} | {fmt(s['total_dBA'])} | "
            f"{s['total_dBA'] - base_tot:+.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if stl:
        (out / "stl").mkdir(exist_ok=True)
        for i in (0, 3):
            n = export_propeller(DESIGNS[i].discretize(30), str(out / "stl" / f"design_{i}.stl"))
            print(f"STL: results/stl/design_{i}.stl ({n} трикутників)")

    if plots:
        make_plots(results, out)


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_plots(results, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2})

    # 1. Загальний рівень за варіантами (одна серія)
    names = [a.design.name for a in results]
    tot = [a.summary()["total_dBA"] for a in results]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    y = np.arange(len(names))[::-1]
    ax.barh(y, np.array(tot) - 40, left=40, color=SERIES[0], height=0.55)
    for yi, v in zip(y, tot):
        ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, names)
    ax.set_xlim(40, max(tot) + 4)
    ax.set_xlabel("Загальний рівень, дБ(A) — 1 м, 45° під гвинтом")
    ax.set_title("Шум за однакової тяги", loc="left", fontsize=12, color=TEXT)
    _style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(out / "summary_dba.png")
    plt.close(fig)

    # 2. Спектри (1/3 октави, A-зважені) для 4 ключових варіантів
    pick = [0, 3, 2, 6]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for ci, i in enumerate(pick):
        n = results[i].noise[0]
        ax.semilogx(n.centers, n.total_bands + a_weighting(n.centers), color=SERIES[ci], lw=2,
                    label=results[i].design.name)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Рівень у 1/3 октави, дБ(A)")
    ax.set_ylim(0, None)
    ax.set_title("Спектр: тональні + широкосмугові складові", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "spectra.png")
    plt.close(fig)

    # 3. Напрямленість: загальний дБ(A) за кутом від площини
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for ci, i in enumerate(pick):
        ring = results[i].noise[1:]
        el = [np.rad2deg(np.arcsin(n.observer.position[2] / np.linalg.norm(n.observer.position))) for n in ring]
        ax.plot(el, [n.total_dBA for n in ring], color=SERIES[ci], lw=2, marker="o", ms=4,
                label=results[i].design.name)
    ax.set_xlabel("Кут від площини гвинта, ° (− під гвинтом, + над)")
    ax.set_ylabel("дБ(A) на 1 м")
    ax.set_title("Напрямленість", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "directivity.png")
    plt.close(fig)

    # 4. Механізми шуму базового варіанта
    n = results[0].noise[0]
    aw = a_weighting(n.centers)
    lv = n.broadband.levels
    series = [
        ("Тональний (товщина + навантаження)", n.tonal_bands),
        ("TBL-TE, сторона розрідження", lv["tbl_s"]),
        ("TBL-TE, кут атаки / відрив", lv["tbl_alpha"]),
        ("Затуплена задня кромка", lv["bluntness"]),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for ci, (lab, l) in enumerate(series):
        m = np.isfinite(l)
        ax.semilogx(n.centers[m], (l + aw)[m], color=SERIES[ci], lw=2, label=lab,
                    marker="o" if ci == 0 else None, ms=4)
    ax.set_ylim(0, None)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Рівень у 1/3 октави, дБ(A)")
    ax.set_title(f"Звідки шум: {results[0].design.name}", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "mechanisms.png")
    plt.close(fig)

    # 5. Геометрія: вигляд зверху (контур лопаті) база vs тихий
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    for ci, i in enumerate((0, 3)):
        d = results[i].design
        b = d.discretize(60)
        sec = b.section_points(b.r_edges, n_chord=20)
        le = sec[:, 20, :]
        te = sec[:, 0, :]
        xs = np.r_[le[:, 0], te[::-1, 0], le[:1, 0]] * 1000
        ys = np.r_[le[:, 1], te[::-1, 1], le[:1, 1]] * 1000
        ax.plot(xs, ys, color=SERIES[ci], lw=2, label=d.name)
    ax.set_aspect("equal")
    ax.set_xlabel("Радіус, мм")
    ax.set_ylabel("мм (+ напрям руху)")
    ax.set_title("Контур лопаті, вигляд зверху", loc="left", fontsize=12, color=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "planform.png")
    plt.close(fig)
    # 6. 3D-вигляд тихого варіанта
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from propnoise.stl import propeller_triangles
    tris = propeller_triangles(results[3].design.discretize(30)) * 1000
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.45 + 0.55 * np.clip(n @ np.array([0.3, -0.4, 0.86]), 0, 1)
    base_rgb = np.array(matplotlib.colors.to_rgb(SERIES[0]))
    fig = plt.figure(figsize=(7, 5), dpi=150)
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(tris, facecolors=shade[:, None] * base_rgb, edgecolors="none"))
    lim = results[3].design.radius * 1000 * 0.8
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim / 2, lim / 2)
    ax.set_box_aspect((2, 2, 1))
    ax.view_init(elev=35, azim=-60)
    ax.set_axis_off()
    ax.set_title(results[3].design.name, color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "geometry_3d.png", bbox_inches="tight")
    plt.close(fig)
    print("Графіки: results/*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--thrust", type=float, default=2.0, help="тяга на гвинт, Н (2 Н ~ 200 гс, висіння ~800 г квадрика)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-stl", action="store_true")
    args = ap.parse_args()
    run(args.thrust, not args.no_plots, not args.no_stl)
