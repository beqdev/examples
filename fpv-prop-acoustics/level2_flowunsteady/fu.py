"""Інструмент рівня 2: експорт варіантів у FLOWUnsteady і акустична постобробка.

    python fu.py list                                   # варіанти з рівня 1
    python fu.py export "тихий" --thrust 2.0            # база + кейс cases/<slug>/case.toml
    ./run.sh cases/<slug>/case.toml                     # розрахунок у Julia (на Mac)
    python fu.py post cases/<slug>/case.toml            # акустика рівня 2 + порівняння з рівнем 1
    python fu.py synth cases/dji9443.toml               # "сухий" прогін без Julia: запис з BEMT

Запускати з каталогу level2_flowunsteady (або вказувати шляхи відносно нього).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib          # type: ignore

from propnoise import Air, analyze, trim_rpm  # noqa: E402
from propnoise.analysis import Observer  # noqa: E402
from propnoise.designs import DESIGNS, get_design  # noqa: E402
from propnoise.flowunsteady import blade_azimuth_warning, export_database, load_database, slug  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


# ------------------------------------------------------------------------------- кейс

def load_case(path: Path) -> dict:
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    cfg["_path"] = path.resolve()
    cfg["_dir"] = path.resolve().parent
    return cfg


def case_air(cfg) -> Air:
    a = cfg.get("air", {})
    rho = a.get("rho", 1.225)
    return Air(rho=rho, c0=a.get("c0", 340.3), nu=a.get("mu", 1.81e-5) / rho)


def case_design(cfg):
    ac = cfg.get("acoustics", {})
    if ac.get("design"):
        return get_design(ac["design"])
    c = cfg["case"]
    return load_database(c["rotor_file"], cfg["_dir"] / c["data_path"],
                         te_thickness_mm=ac.get("te_thickness_mm", 0.3),
                         te_angle_deg=ac.get("te_angle_deg", 16.0), tip_shape=ac.get("tip_shape", "round"))


def case_observers(cfg) -> list[Observer]:
    mics = cfg.get("acoustics", {}).get("mics", [[1.0, -45.0]])
    obs = []
    for m in mics:
        d, el = float(m[0]), float(m[1])
        az = float(m[2]) if len(m) > 2 else 0.0
        obs.append(Observer.at(d, el, az, name=f"{d:g} м, {el:+g}°" + (f", аз. {az:g}°" if az else "")))
    return obs


def run_dir(cfg, fidelity: str | None, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    fid = fidelity or cfg.get("run", {}).get("fidelity", "mid-low")
    return cfg["_dir"] / "runs" / f"{cfg['case']['name']}-{fid}"


# ------------------------------------------------------------------------------- export

CASE_TEMPLATE = """# Кейс рівня 2 для FLOWUnsteady (створено fu.py export)
[case]
name = "{name}"
rotor_file = "{rotor_file}"
data_path = "database"          # відносно цього файлу
rpm = {rpm:.1f}                 # {rpm_note}
CW = false                      # напрямок обертання на шум в ізольованому роторі не впливає
pitch_deg = 0.0
J = 0.0001                      # висіння

[air]
rho = {rho:.6g}
mu = {mu:.6g}
c0 = {c0:.6g}

[run]
fidelity = "{fidelity}"         # smoke | mid-low | mid-high | high
record_revs = 4                 # скільки останніх обертів записувати для акустики
# nrevs = 10                    # перевизначення пресета; також n, nsteps_per_rev, p_per_step
# paraview = true

[acoustics]
design = "{design}"             # параметрична геометрія рівня 1 (для шуму товщини і BPM)
trip = "heavy"                  # BPM: heavy | light | none
mics = [{mics}]                 # [відстань м, кут від площини ° ("-" під гвинтом), азимут °]
"""


def cmd_list(_args):
    for i, d in enumerate(DESIGNS):
        print(f"{i}: {d.name}   ->  {slug(d.name)}")


def cmd_export(args):
    d = get_design(args.design)
    w = blade_azimuth_warning(d)
    if w:
        print(f"УВАГА: {w}. Для FLOWUnsteady лопаті будуть розставлені рівномірно.")
    air = Air.isa(args.altitude)
    rpm = args.rpm if args.rpm else trim_rpm(d, args.thrust, air)
    name = args.name or slug(d.name)
    out = HERE / "cases" / name
    out.mkdir(parents=True, exist_ok=True)
    rotor_file = export_database(d, out / "database", rpm, air, name=name)
    note = f"тяга {args.thrust:g} Н за рівнем 1" if not args.rpm else "задано вручну"
    mics = ", ".join(f"[1.0, {e:g}]" for e in (-45, -22.5, 0, 22.5, 45, -90))
    text = CASE_TEMPLATE.format(name=name, rotor_file=rotor_file, rpm=rpm, rpm_note=note,
                                rho=air.rho, mu=air.nu * air.rho, c0=air.c0, fidelity=args.fidelity,
                                design=d.name.replace('"', '\\"'), mics=mics)
    (out / "case.toml").write_text(text, encoding="utf-8")
    print(f"{d.name}: {rpm:.0f} об/хв")
    print(f"Кейс: {out / 'case.toml'}\nДалі на Mac:  ./run.sh {(out / 'case.toml').relative_to(HERE)}")


# ------------------------------------------------------------------------------- synth

def cmd_synth(args):
    from propnoise.level2 import synthetic_record

    cfg = load_case(Path(args.case))
    d = case_design(cfg)
    air = case_air(cfg)
    a = analyze(d, rpm=cfg["case"]["rpm"], observers=[], air=air)
    rd = cfg["_dir"] / "runs" / f"{cfg['case']['name']}-synthetic"
    rd.mkdir(parents=True, exist_ok=True)
    p = synthetic_record(a.bemt, rd / f"{cfg['case']['name']}_loads.csv", nsteps_per_rev=72,
                         nrevs=cfg.get("run", {}).get("record_revs", 4))
    print(f"Синтетичний запис (стаціонарні навантаження BEMT): {p}")
    print(f"python fu.py post {args.case} --fidelity=synthetic")


# ------------------------------------------------------------------------------- post

def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _read_convergence(path: Path):
    if not path.exists():
        return None
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    h = [c.strip() for c in rows[0]]
    data = np.array([[float(v) for v in r] for r in rows[1:] if r])
    return {k: data[:, i] for i, k in enumerate(h)}


def _bpf_levels(freqs, spl, bpf, k):
    i = int(np.argmin(np.abs(freqs - k * bpf)))
    return float(spl[i])


def cmd_post(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from propnoise import zawodny
    from propnoise.level2 import compute_l2, read_record, vpm_section_state

    cfg = load_case(Path(args.case))
    rd = run_dir(cfg, args.fidelity, args.run)
    name = cfg["case"]["name"]
    rec_path = rd / f"{name}_loads.csv"
    if not rec_path.exists():
        sys.exit(f"Немає запису {rec_path}. Спершу ./run.sh {args.case} (або python fu.py synth ...)")
    air = case_air(cfg)
    d = case_design(cfg)
    obs = case_observers(cfg)
    trip = args.trip or cfg.get("acoustics", {}).get("trip", "heavy")
    rec = read_record(rec_path)
    B = rec.n_blades
    bpf = rec.rpm / 60 * B
    print(f"Запис: {rec.t.size} кроків, {(rec.t[-1] - rec.t[0]) * rec.omega / 2 / math.pi:.2f} оберту, "
          f"{rec.rpm:.0f} об/хв, {B} лопаті, система {'дзеркальна' if rec.frame['mirrored'] else 'права'}")

    l1 = analyze(d, rpm=rec.rpm, observers=obs, air=air, trip=trip)
    _, l2 = compute_l2(d, rec, obs, air, n_revs=args.revs, trip=trip)
    out = rd / "acoustics"
    out.mkdir(exist_ok=True)

    sl = rec.window(args.revs)
    T2, Q2 = float(rec.thrust[sl].mean()), float(rec.torque[sl].mean())
    lines = [f"# Рівень 2 (FLOWUnsteady) vs рівень 1 (BEMT): {name}", "",
             f"Запис: `{rec_path.relative_to(HERE) if rec_path.is_relative_to(HERE) else rec_path}`, "
             f"{rec.rpm:.0f} об/хв, BPF = {bpf:.0f} Гц, BPM trip = {trip}.", "",
             "| | Рівень 1 | Рівень 2 | Δ |", "|---|---|---|---|",
             f"| Тяга, Н | {l1.bemt.thrust:.3f} | {T2:.3f} | {100 * (T2 / l1.bemt.thrust - 1):+.1f}% |",
             f"| Момент, Н·м | {l1.bemt.torque:.4f} | {Q2:.4f} | {100 * (Q2 / l1.bemt.torque - 1):+.1f}% |",
             f"| Пульсація тяги (розмах), % | 0 | {100 * np.ptp(rec.thrust[sl]) / T2:.2f} | |", "",
             "| Мікрофон | BPF1 L1 | BPF1 L2 | BPF2 L1 | BPF2 L2 | BPF3 L1 | BPF3 L2 | тон дБ(A) L1 | L2 | "
             "шир. дБ(A) L1 | L2 | разом дБ(A) L1 | L2 |",
             "|---|" + "---|" * 12]
    rows_csv = []
    for n1, n2 in zip(l1.noise, l2):
        f1, s1 = n1.tonal.freqs, n1.tonal.spl_total
        f2, s2 = n2.total.harmonics(12 * B)
        b1 = [_bpf_levels(f1, s1, bpf, k) for k in (1, 2, 3)]
        b2 = [_bpf_levels(f2, s2, bpf, k) for k in (1, 2, 3)]
        t2, bb2, tot2 = n2.tonal_dBA, n2.broadband_dBA, n2.total_dBA
        lines.append(f"| {n2.name} | " + " | ".join(f"{x:.1f}" for x in
                     (b1[0], b2[0], b1[1], b2[1], b1[2], b2[2], n1.tonal_dBA, t2, n1.broadband_dBA, bb2,
                      n1.total_dBA, tot2)) + " |")
        rows_csv.append([n2.name, *b1, *b2, n1.tonal_dBA, t2, n1.broadband_dBA, bb2, n1.total_dBA, tot2])
    lines += ["", "Рівні тонів — дБ re 20 мкПа; L2 = навантаження з VPM (нестаціонарне) + товщина + BPM з кутами атаки VPM."]

    is_dji = "dji9443" in name.lower()
    if is_dji:
        z = zawodny.load()
        lines += ["", "## Порівняння з експериментом Zawodny et al. (2016)", "",
                  "| Кут | BPF1 експ. | L1 | L2 | BPF2 експ. | L1 | L2 | OASPL(A) експ. | L1 | L2 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for ob, n1, n2, row in zip(obs, l1.noise, l2, rows_csv):
            el = math.degrees(math.asin(ob.position[2] / np.linalg.norm(ob.position)))
            e1 = np.interp(el, *z["bpf1"])
            e2 = np.interp(el, *z["bpf2"])
            ea = np.interp(el, *z["oaspl_a"])
            lines.append(f"| {el:+.1f}° | {e1:.1f} | {row[1]:.1f} | {row[4]:.1f} | {e2:.1f} | {row[2]:.1f} | "
                         f"{row[5]:.1f} | {ea:.1f} | {row[11]:.1f} | {row[12]:.1f} |")

    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "levels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mic", "BPF1_L1", "BPF2_L1", "BPF3_L1", "BPF1_L2", "BPF2_L2", "BPF3_L2",
                    "tonal_dBA_L1", "tonal_dBA_L2", "bb_dBA_L1", "bb_dBA_L2", "total_dBA_L1", "total_dBA_L2"])
        for r in rows_csv:
            w.writerow([r[0]] + [f"{v:.2f}" for v in r[1:]])

    # ---- графіки: навантаження
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    ax = axs[0]
    conv = _read_convergence(rd / f"{name}_convergence.csv")
    if conv is not None and "CT_1" in conv:
        ax.plot(conv["ref age (deg)"] / 360, conv["CT_1"], color=SERIES[0], lw=1.5, label="CT, FLOWUnsteady")
        ax.axhline(l1.bemt.ct, color=SERIES[1], lw=1.5, ls="--", label="CT, рівень 1")
        ax.set_xlabel("Оберт")
        ax.set_ylabel("CT = T / (ρ n² D⁴)")
    else:
        ax.plot(rec.revs, rec.thrust, color=SERIES[0], lw=1.5, label="тяга, запис")
        ax.axhline(l1.bemt.thrust, color=SERIES[1], lw=1.5, ls="--", label="рівень 1")
        ax.set_xlabel("Оберт від початку запису")
        ax.set_ylabel("Тяга, Н")
    ax.set_title("Збіжність", color=TEXT, loc="left")
    ax.legend(frameon=False)
    r_v, a_v, w_v = vpm_section_state(rec, args.revs)
    o = np.argsort(r_v)
    b1 = l1.bemt.blade
    m0 = rec.blade == 0
    dT2 = -rec.f_air[sl][:, m0, 2].mean(axis=0) / rec.dr[m0]
    ax = axs[1]
    ax.plot(b1.r / b1.R, l1.bemt.dT, color=SERIES[1], lw=2, ls="--", label="рівень 1 (BEMT)")
    ax.plot(rec.r[m0] / b1.R, dT2, color=SERIES[0], lw=2, marker="o", ms=3, label="рівень 2 (VPM)")
    ax.set_xlabel("r / R")
    ax.set_ylabel("dT/dr, Н/м (одна лопать)")
    ax.set_title("Розподіл тяги", color=TEXT, loc="left")
    ax.legend(frameon=False)
    ax = axs[2]
    ax.plot(b1.r / b1.R, np.rad2deg(l1.bemt.alpha), color=SERIES[1], lw=2, ls="--", label="рівень 1")
    ax.plot(r_v[o] / b1.R, np.rad2deg(a_v[o]), color=SERIES[0], lw=2, marker="o", ms=3, label="рівень 2")
    ax.set_xlabel("r / R")
    ax.set_ylabel("Кут атаки, °")
    ax.set_title("Кут атаки (для BPM)", color=TEXT, loc="left")
    ax.legend(frameon=False)
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "loads.png", bbox_inches="tight")
    plt.close(fig)

    # ---- графіки: спектри першого мікрофона
    n1, n2 = l1.noise[0], l2[0]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6), dpi=150)
    ax = axs[0]
    f2, s2 = n2.total.spectrum()
    m = f2 > 0
    ax.vlines(n1.tonal.freqs, -20, n1.tonal.spl_total, color=SERIES[1], lw=2.2, label="рівень 1: тони")
    ax.plot(f2[m], s2[m], color=SERIES[0], lw=1.0, label="рівень 2: тиск (FFT)")
    if is_dji:
        fz, sz = z["narrowband"]
        ax.plot(fz, sz, color=TEXT2, lw=0.8, alpha=0.8, label="експеримент")
    ax.set_xscale("log")
    ax.set_xlim(50, min(20000, f2[-1]))
    ax.set_ylim(0, max(80, float(np.max(s2)) + 10))
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("SPL, дБ")
    ax.set_title(f"Вузькосмуговий спектр, {n2.name}", color=TEXT, loc="left")
    ax.legend(frameon=False)
    ax = axs[1]
    c = n2.centers
    ax.plot(c, n1.total_bands, color=SERIES[1], lw=2, ls="--", marker="s", ms=3, label="рівень 1")
    ax.plot(c, n2.total_bands, color=SERIES[0], lw=2, marker="o", ms=3, label="рівень 2")
    ax.plot(c, n2.broadband.total, color=SERIES[2], lw=1.5, label="рівень 2: BPM")
    if is_dji:
        fz, sz = z["oto"]
        ax.plot(fz, sz, color=TEXT, lw=0, marker="D", ms=4, label="експеримент")
    ax.set_xscale("log")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("SPL у 1/3 октави, дБ")
    ax.set_title("1/3-октавний спектр", color=TEXT, loc="left")
    ax.legend(frameon=False)
    for ax in axs:
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "spectra.png", bbox_inches="tight")
    plt.close(fig)

    # ---- напрямленість BPF1/BPF2 (якщо мікрофони на одній відстані)
    if len(obs) >= 3:
        el = np.array([math.degrees(math.asin(o_.position[2] / np.linalg.norm(o_.position))) for o_ in obs])
        o = np.argsort(el)
        R = np.array(rows_csv, dtype=object)
        fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
        for k, (i1, i2, lab) in enumerate([(1, 4, "BPF1"), (2, 5, "BPF2")]):
            ax.plot(el[o], R[o, i1].astype(float), color=SERIES[k], lw=1.5, ls="--", label=f"{lab} рівень 1")
            ax.plot(el[o], R[o, i2].astype(float), color=SERIES[k], lw=2, marker="o", ms=4, label=f"{lab} рівень 2")
        if is_dji:
            for k, key in enumerate(("bpf1", "bpf2")):
                ax.plot(*z[key], color=SERIES[k], lw=0, marker="D", ms=5, mfc="white", label=f"BPF{k + 1} експеримент")
        ax.set_xlabel("Кут від площини обертання, ° (− під гвинтом)")
        ax.set_ylabel("SPL, дБ")
        ax.set_title("Напрямленість тонів", color=TEXT, loc="left")
        ax.legend(frameon=False, ncol=2, fontsize=8)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "directivity.png", bbox_inches="tight")
        plt.close(fig)

    print("\n".join(lines))
    print(f"\nЗбережено: {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="варіанти рівня 1").set_defaults(fn=cmd_list)
    e = sub.add_parser("export", help="варіант рівня 1 -> база + кейс FLOWUnsteady")
    e.add_argument("design", help="номер, назва або її частина (див. list)")
    g = e.add_mutually_exclusive_group()
    g.add_argument("--thrust", type=float, default=2.0, help="тяга на гвинт, Н (оберти підбираються)")
    g.add_argument("--rpm", type=float)
    e.add_argument("--fidelity", default="mid-low")
    e.add_argument("--altitude", type=float, default=0.0, help="висота ISA, м")
    e.add_argument("--name")
    e.set_defaults(fn=cmd_export)
    s = sub.add_parser("synth", help="синтетичний запис з BEMT (перевірка конвеєра без Julia)")
    s.add_argument("case")
    s.set_defaults(fn=cmd_synth)
    p = sub.add_parser("post", help="акустика за записом FLOWUnsteady")
    p.add_argument("case")
    p.add_argument("--fidelity", help="яку папку runs/<name>-<fidelity> брати (за замовчуванням з кейсу)")
    p.add_argument("--run", help="явний шлях до папки розрахунку")
    p.add_argument("--revs", type=int, default=None, help="скільки останніх обертів брати (за замовч. усі записані)")
    p.add_argument("--trip", choices=["heavy", "light", "none"])
    p.set_defaults(fn=cmd_post)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
