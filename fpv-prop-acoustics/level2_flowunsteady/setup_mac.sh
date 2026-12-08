#!/usr/bin/env bash
# Встановлення FLOWUnsteady на macOS (Apple Silicon, M1–M5).
#
#   cd fpv-prop-acoustics/level2_flowunsteady
#   ./setup_mac.sh              # Julia 1.10 + FLOWUnsteady + Python для PyCall, ~15–30 хв
#   ./setup_mac.sh --paraview   # те саме + ParaView через Homebrew (для перегляду сліду)
#   ./setup_mac.sh --smoke      # після встановлення прогнати короткий тест (~2–5 хв)
#
# Скрипт нічого не ставить системно, крім juliaup (у ~/.juliaup) і, за бажанням, ParaView.
# Пакети Julia йдуть у окреме середовище ./env, Python для PyCall — у Conda.jl (~/.julia/conda).
set -euo pipefail
cd "$(dirname "$0")"

JULIA_VERSION="1.10"      # FLOWUnsteady офіційно підтримує Julia до 1.10
WANT_PARAVIEW=0
WANT_SMOKE=0
for a in "$@"; do
  case "$a" in
    --paraview) WANT_PARAVIEW=1 ;;
    --smoke) WANT_SMOKE=1 ;;
    *) echo "невідомий параметр: $a"; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Увага: скрипт написаний для macOS; на Linux кроки ті самі, але ParaView ставте пакетним менеджером."
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Увага: це не Apple Silicon ($(uname -m)). Якщо термінал запущено під Rosetta — відкрийте нативний."
fi

# 1) juliaup — офіційний менеджер версій Julia
if ! command -v juliaup >/dev/null 2>&1; then
  if [[ -x "$HOME/.juliaup/bin/juliaup" ]]; then
    export PATH="$HOME/.juliaup/bin:$PATH"
  elif command -v brew >/dev/null 2>&1; then
    echo ">> Встановлюю juliaup через Homebrew"
    brew install juliaup
  else
    echo ">> Встановлюю juliaup (install.julialang.org)"
    curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel "$JULIA_VERSION"
    export PATH="$HOME/.juliaup/bin:$PATH"
  fi
fi

echo ">> Julia $JULIA_VERSION"
juliaup add "$JULIA_VERSION" >/dev/null 2>&1 || true
JULIA=(julia "+$JULIA_VERSION")
"${JULIA[@]}" --version

# 2) пакети (Conda/PyCall, FLOWUnsteady і залежності з github.com/byuflowlab)
export MPLBACKEND=Agg
"${JULIA[@]}" --project=env setup.jl

# 3) ParaView (необов'язково)
if [[ $WANT_PARAVIEW == 1 ]]; then
  if command -v brew >/dev/null 2>&1; then
    brew install --cask paraview
  else
    echo "Homebrew не знайдено: завантажте ParaView з https://www.paraview.org/download/"
  fi
fi

# 4) короткий тест
if [[ $WANT_SMOKE == 1 ]]; then
  ./run.sh cases/dji9443.toml --fidelity=smoke
fi

cat <<'MSG'

Готово. Далі:
  ./run.sh cases/dji9443.toml                       # валідація на DJI 9443 (mid-low, ~10–20 хв)
  python fu.py post cases/dji9443.toml              # акустика + порівняння з експериментом
  python fu.py export "тихий" --thrust 2.0          # експорт свого варіанта з рівня 1
MSG
