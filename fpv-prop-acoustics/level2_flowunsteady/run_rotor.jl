#=##############################################################################
Рівень 2: одиночний ротор на висінні у FLOWUnsteady (rVPM + actuator line)
з записом навантажень на кожному кроці для акустики в Python (fu.py post).

    ./run.sh cases/dji9443.toml                     # параметри з файлу кейсу
    ./run.sh cases/dji9443.toml --fidelity=mid-high --nrevs=12

Основа — офіційний приклад FLOWUnsteady examples/rotorhover/rotorhover.jl
(DJI 9443, Zawodny & Boyd 2016). Відмінності:
  * параметри читаються з TOML (кейс створює `python fu.py export ...`);
  * пресети точності "smoke" / "mid-low" / "mid-high" / "high";
  * функція-реєстратор пише <run>_loads.csv: геометрію елементів, навантаження,
    відносну швидкість і циркуляцію на кожному кроці останніх `record_revs` обертів.
Вихід: <каталог кейсу>/runs/<name>-<fidelity>/
=###############################################################################

import TOML
using Printf

length(ARGS) >= 1 || error("використання: run_rotor.jl cases/<кейс>.toml [--ключ=значення ...]")
const CASE_FILE = abspath(ARGS[1])
const CASE_DIR = dirname(CASE_FILE)
cfg = TOML.parsefile(CASE_FILE)
casec = cfg["case"]
airc = get(cfg, "air", Dict{String,Any}())
runc = get(cfg, "run", Dict{String,Any}())

# перевизначення з командного рядка: --ключ=значення (секція [run])
for a in ARGS[2:end]
    m = match(r"^--([A-Za-z_]+)=(.*)$", a)
    m === nothing && error("невідомий аргумент $a (очікується --ключ=значення)")
    k, v = m.captures
    runc[k] = v == "true" ? true : v == "false" ? false :
              something(tryparse(Int, v), tryparse(Float64, v), Some(String(v)))
end

if !get(runc, "show_plots", false)
    ENV["MPLBACKEND"] = "Agg"          # графіки моніторів лише у файли
end

import FLOWUnsteady as uns
import FLOWVLM as vlm
import FLOWVPM as vpm

# ------------------------------------------------------------------ параметри
name        = casec["name"]
rotor_file  = casec["rotor_file"]
data_path   = normpath(joinpath(CASE_DIR, casec["data_path"]))
RPM         = Float64(casec["rpm"])
CW          = get(casec, "CW", false)
pitch       = Float64(get(casec, "pitch_deg", 0.0))
J           = Float64(get(casec, "J", 0.0001))      # майже нуль: висіння (як у прикладі)
AOA         = 0.0

rho          = Float64(get(airc, "rho", 1.225))
mu           = Float64(get(airc, "mu", 1.81e-5))
speedofsound = Float64(get(airc, "c0", 340.3))

fidelity    = String(get(runc, "fidelity", "mid-low"))
R, B        = uns.read_rotor(rotor_file; data_path=data_path)[[1, 3]]

presets = Dict(
    #             n,  steps/rev, p/step, sigma_surf, sigmafactor_vpmonvlm, shed_start, suppress_fountain, integr., SFS, nrevs
    "smoke"    => (12,  36, 2, R/10, 1.0, false, true,  vpm.euler,       :none,    3),
    "mid-low"  => (20,  36, 4, R/10, 1.0, false, true,  vpm.euler,       :none,   10),
    "mid-high" => (50,  72, 2, R/10, 1.0, false, true,  vpm.rungekutta3, :none,   10),
    "high"     => (50, 360, 2, R/80, 5.5, true,  false, vpm.rungekutta3, :dynamic, 10),
)
haskey(presets, fidelity) || error("fidelity має бути одним з $(collect(keys(presets)))")
(n0, spr0, pps0, sigma_rotor_surf, sigmafactor_vpmonvlm, shed_starting, suppress_fountain,
    vpm_integration, sfs, nrevs0) = presets[fidelity]

n               = Int(get(runc, "n", n0))                     # елементів на лопать
nsteps_per_rev  = Int(get(runc, "nsteps_per_rev", spr0))
p_per_step      = Int(get(runc, "p_per_step", pps0))
nrevs           = Int(get(runc, "nrevs", nrevs0))
record_revs     = min(Int(get(runc, "record_revs", 4)), nrevs)
vpm_SFS = sfs == :dynamic ?
    vpm.DynamicSFS(vpm.Estr_fmm, vpm.pseudo3level_positive; alpha=0.999, maxC=1.0,
                   clippings=[vpm.clipping_backscatter]) : vpm.SFS_none

run_name  = name
save_path = joinpath(CASE_DIR, "runs", "$(name)-$(fidelity)")
nsteps_save = Int(get(runc, "nsteps_save", nsteps_per_rev))   # VTK раз на оберт (а не кожен крок)
paraview  = get(runc, "paraview", false)

magVinf  = J * RPM / 60 * (2 * R)
Vinf(X, t) = magVinf * [cosd(AOA), sind(AOA), 0]
Matip = 2pi * RPM / 60 * R / speedofsound
ReD = 2pi * RPM / 60 * R * rho / mu * 2R

nsteps = nrevs * nsteps_per_rev
ttot = nsteps / nsteps_per_rev / (RPM / 60)
record_from_step = nsteps - record_revs * nsteps_per_rev

println("""
Кейс:       $name   ($rotor_file, база $data_path)
Точність:   $fidelity: n=$n, кроків/оберт=$nsteps_per_rev, частинок/крок=$p_per_step, обертів=$nrevs
RPM=$RPM  Mtip=$(round(Matip, digits=3))  ReD=$(round(ReD, sigdigits=3))  потоків Julia: $(Threads.nthreads())
Запис навантажень: останні $record_revs обертів -> $(joinpath(save_path, run_name * "_loads.csv"))
""")

# ------------------------------------------------------------------ геометрія
rotor = uns.generate_rotor(rotor_file; pitch=pitch, n=n, CW=CW, blade_r=1/10,
                           altReD=[RPM, J, mu / rho], xfoil=false,
                           read_polar=vlm.ap.read_polar2, data_path=data_path,
                           verbose=true, plot_disc=false)

system = vlm.WingSystem()
vlm.addwing(system, "Rotor", rotor)
rotors = [rotor]
wake_system = vlm.WingSystem()
vlm.addwing(wake_system, "Rotor", rotor)
vehicle = uns.UVLMVehicle(system; rotor_systems=(rotors,), wake_system=wake_system)

maneuver = uns.KinematicManeuver((), (t -> 1.0,), t -> zeros(3), t -> zeros(3))
simulation = uns.Simulation(vehicle, maneuver, 0.0, RPM, ttot; Vinit=zeros(3), Winit=zeros(3))

# ------------------------------------------------------------------ параметри розв'язувача (як у прикладі)
max_particles = ((2 * n + 1) * B) * nsteps * p_per_step + 1
lambda_vpm = 2.125
sigma_vpm_overwrite = lambda_vpm * 2pi * R / (nsteps_per_rev * p_per_step)
hubtiploss_correction = ((0.4, 5, 0.1, 0.05), (2, 1, 0.25, 0.05))

# придушення "фонтана" біля маточини на перших обертах
no_shedding_Rthreshold = suppress_fountain ? 0.35 : 0.0
no_shedding_nstepsthreshold = 3 * nsteps_per_rev
omit_shedding = []
function wake_treatment_supress(sim, args...; optargs...)
    if sim.nt == 1
        for i in 1:vlm.get_m(rotor)
            HS = vlm.getHorseshoe(rotor, i)
            if uns.vlm.norm(HS[5] - vlm._get_O(rotor)) <= no_shedding_Rthreshold * R
                push!(omit_shedding, i)
            end
        end
    end
    if sim.nt == no_shedding_nstepsthreshold
        omit_shedding .= -1
    end
    return false
end

# ------------------------------------------------------------------ реєстратор навантажень
const RECORD_COLUMNS = "step,t,rotor,blade,elem,r,chord,theta_deg,ax,ay,az,bx,by,bz,fx,fy,fz,wx,wy,wz,gamma"

function element_endpoints(rotor, blade, j)
    # кінці зв'язаного вихору (лінія 1/4 хорди) у глобальній системі
    try
        HS = vlm.getHorseshoe(blade, j)
        return HS[2], HS[3]
    catch err
        # запасний варіант: контрольна точка ± половина розмаху вздовж радіуса
        CP = vlm.getControlPoint(blade, j)
        O = vlm._get_O(rotor)
        r = rotor._r
        lo = j == 1 ? rotor.hubR : (r[j-1] + r[j]) / 2
        hi = j == length(r) ? rotor.rotorR : (r[j] + r[j+1]) / 2
        er = (CP - O) / uns.vlm.norm(CP - O)
        return CP - (r[j] - lo) * er, CP + (hi - r[j]) * er
    end
end

function generate_load_recorder(rotors, fname, from_step)
    started = Ref(false)
    function recorder(sim, PFIELD, T, DT; optargs...)
        nt = sim.nt
        nt < from_step && return false
        open(fname, started[] ? "a" : "w") do io
            if !started[]
                println(io, RECORD_COLUMNS)
                started[] = true
            end
            for (ri, rot) in enumerate(rotors)
                loads = rot.sol["DistributedLoad"]["field_data"]   # Н/м на лопать, глобальна система
                inflow = rot.sol["GlobInflow"]["field_data"]       # відносна швидкість повітря, м/с
                for bi in 1:rot.B
                    blade = vlm.get_blade(rot, bi)
                    gam = blade.sol["Gamma"]
                    for j in 1:vlm.get_m(blade)
                        A, Bp = element_endpoints(rot, blade, j)
                        F = loads[bi][j]
                        W = inflow[bi][j]
                        @printf(io, "%d,%.10e,%d,%d,%d,%.8e,%.8e,%.8e,", nt, T, ri, bi, j,
                                rot._r[j], rot._chord[j], rot._theta[j])
                        @printf(io, "%.9e,%.9e,%.9e,%.9e,%.9e,%.9e,", A[1], A[2], A[3], Bp[1], Bp[2], Bp[3])
                        @printf(io, "%.9e,%.9e,%.9e,%.9e,%.9e,%.9e,%.9e\n", F[1], F[2], F[3], W[1], W[2], W[3], gam[j])
                    end
                end
            end
        end
        return false
    end
    return recorder
end

# ------------------------------------------------------------------ монітори
monitor_rotor = uns.generate_monitor_rotors(rotors, J, rho, RPM, nsteps;
                                            t_scale=RPM / 60, t_lbl="Revolutions",
                                            save_path=save_path, run_name=run_name,
                                            figname="rotor monitor")
recorder = generate_load_recorder(rotors, joinpath(save_path, run_name * "_loads.csv"), record_from_step)
runtime_function = uns.concatenate(monitor_rotor, wake_treatment_supress, recorder)

# ------------------------------------------------------------------ розрахунок
println("Розрахунок...")
t0 = time()
uns.run_simulation(simulation, nsteps;
                   Vinf=Vinf, rho=rho, mu=mu, sound_spd=speedofsound,
                   p_per_step=p_per_step, max_particles=max_particles,
                   vpm_integration=vpm_integration, vpm_viscous=vpm.Inviscid(), vpm_SFS=vpm_SFS,
                   sigma_vlm_surf=sigma_rotor_surf, sigma_rotor_surf=sigma_rotor_surf,
                   sigma_vpm_overwrite=sigma_vpm_overwrite, sigmafactor_vpmonvlm=sigmafactor_vpmonvlm,
                   vlm_rlx=0.5, hubtiploss_correction=hubtiploss_correction,
                   shed_starting=shed_starting, shed_unsteady=true, unsteady_shedcrit=0.001,
                   omit_shedding=omit_shedding,
                   extra_runtime_function=runtime_function,
                   save_path=save_path, run_name=run_name, prompt=false,
                   nsteps_save=nsteps_save,
                   save_wopwopin=get(runc, "save_wopwopin", false),
                   save_code=@__FILE__)
cp(CASE_FILE, joinpath(save_path, "case.toml"); force=true)
@printf("Готово за %.1f хв. Результати: %s\n", (time() - t0) / 60, save_path)
println("Акустика:  python fu.py post $(relpath(CASE_FILE, @__DIR__)) --fidelity=$fidelity")

if paraview
    files = joinpath(save_path, run_name * "_pfield...xmf;")
    for bi in 1:B
        global files
        files *= run_name * "_Rotor_Blade$(bi)_loft...vtk;"
    end
    run(`paraview --data=$(files)`)
end
