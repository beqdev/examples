#!/usr/bin/env bash
# Запуск розрахунку FLOWUnsteady для кейсу:  ./run.sh cases/<кейс>.toml [--fidelity=mid-high] [--nrevs=12] ...
# Потоки: усі ядра (-t auto). Обмежити: JULIA_NUM_THREADS=8 ./run.sh ...
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -ge 1 ]] || { echo "використання: ./run.sh cases/<кейс>.toml [--ключ=значення ...]"; exit 1; }
export PATH="$HOME/.juliaup/bin:$PATH"
export MPLBACKEND="${MPLBACKEND:-Agg}"
THREADS="${JULIA_NUM_THREADS:-auto}"
exec julia +1.10 --project=env -t "$THREADS" run_rotor.jl "$@"
