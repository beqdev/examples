#=
Встановлення FLOWUnsteady у локальне середовище ./env (викликається з setup_mac.sh):

    julia +1.10 --project=env setup.jl

Кроки повторюють офіційну інструкцію FLOWUnsteady (docs/src/installation/general.md):
  1. Python 3.9 у Conda.jl + matplotlib/mpmath/scipy, PyCall прив'язується до нього
     (AirfoilPrep.jl — обгортка Python-коду; 3.9 рекомендують, щоб уникнути segfault при потоках);
  2. пакети byuflowlab з GitHub: AirfoilPrep, FLOWVLM, FLOWNoise, BPM, FLOWVPM, FLOWUnsteady;
  3. перевірка імпорту в окремому процесі (щоб підхопився перезібраний PyCall).
Повторний запуск безпечний: вже встановлене пропускається.
=#
import Pkg

const ENVDIR = abspath(joinpath(@__DIR__, "env"))
Pkg.activate(ENVDIR)

println(">> [1/3] Python для PyCall (Conda.jl, середовище py39)")
Pkg.add(["Conda", "PyCall"])
using Conda
const PYENV = :py39
const PY = joinpath(Conda.ROOTENV, "envs", String(PYENV), "bin", "python")
if !isfile(PY)
    Conda.add("python=3.9", PYENV; channel="conda-forge")
end
Conda.add(["matplotlib", "mpmath", "scipy"], PYENV; channel="conda-forge")
ENV["PYTHON"] = PY
Pkg.build("PyCall")

println(">> [2/3] FLOWUnsteady та залежності (github.com/byuflowlab)")
const URL = "https://github.com/byuflowlab/"
const PKGS = ["AirfoilPrep.jl", "FLOWVLM", "FLOWNoise", "BPM.jl", "FLOWVPM.jl", "FLOWUnsteady"]
Pkg.add([Pkg.PackageSpec(; url=URL * name) for name in PKGS])
Pkg.add(["TOML", "Printf"])      # стандартні бібліотеки, потрібні run_rotor.jl
Pkg.precompile()

println(">> [3/3] Перевірка")
check = """
import PyCall
println("  PyCall Python: ", PyCall.pyversion, "  ", PyCall.python)
for m in ("matplotlib", "mpmath", "scipy"); PyCall.pyimport(m); end
import FLOWUnsteady as uns
println("  FLOWUnsteady: ", pkgversion(uns))
println("  потоків Julia: ", Threads.nthreads(), ", ядер CPU: ", Sys.CPU_THREADS)
R, B = uns.read_rotor("DJI9443.csv"; data_path=uns.def_data_path)[[1, 3]]
println("  база роторів доступна: DJI9443 R = ", R, " м, B = ", B)
"""
run(`$(Base.julia_cmd()) --project=$ENVDIR -t auto -e $check`)
println("\nFLOWUnsteady встановлено в $ENVDIR")
