#!/usr/bin/env bash
# SCORR experiment entry points. Run from the repository root.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
PY="${PYTHON:-python3}"
if [[ -z ${PYTHON:-} && -z ${VIRTUAL_ENV:-} && -x .venv/bin/python ]]; then
    PY="$PWD/.venv/bin/python"
fi
SOLVER="${SCORR_PYTHON:-$PY}"
C=experiment_jobs/baseline_comparison
A=experiment_jobs/ablation
T=experiment_jobs/transport
E=experiment_jobs/sensitivity
task="${1:-verify}"
if (($#)); then shift; fi

case "$task" in
    data|verify|baselines|smoke|check)
        if (($#)); then
            printf '%s takes no arguments. See ./run.sh help\n' "$task" >&2
            exit 2
        fi ;;
esac

case "$task" in
# Reference data and quick checks
# ./run.sh data                Check the 24 benchmarks and two transport networks
# ./run.sh verify              Validate the supplied solutions, trajectories and tables
# ./run.sh baselines           Replay all available baseline orders
# ./run.sh check               Run fixed-round regression tests
# ./run.sh smoke               Run a one-second search on 64 nodes
# ./run.sh tables              Rebuild Tables 2-4 from the supplied runs
# ./run.sh plots               Rebuild Figures 3-10, C.1-C.3, D.1-D.2 and E.1
    data) "$PY" -B -c 'import data; data.verify()' ;;
    verify) "$PY" -B -m scorr.report ;;
    baselines) "$PY" -B -c 'from baseline.sequences import verify; verify()' ;;
    check) "$SOLVER" -B -m scorr.check ;;
    smoke) "$SOLVER" -B "$C/run.py" --network moreno_train_train --cost unit --ratio 0.05 --seconds 1 ;;
    tables) "$PY" -B -m scorr.tables "$@" ;;
    plots)
        for section in "$C" "$A" "$T" "$E"; do
            "$PY" -B "$section/plot.py" "$@"
        done ;;

# Sections 5.2-5.3 and Appendix C
# ./run.sh main --seeds 0-4 --list
# ./run.sh main --seeds 0-4 --output reruns/study
# ./run.sh AT-ILS --seeds 0-4 --output reruns/study
# ./run.sh GND                 Replay fixed orders; add --native for a new solve
# ./run.sh GNDR
# ./run.sh EGND
# ./run.sh FINDER              Replay only
# ./run.sh table-main --input reruns/study
# ./run.sh plot-main --input reruns/study
    main) "$SOLVER" -B "$C/run.py" "$@" ;;
    AT-ILS) "$SOLVER" -B baseline/AT-ILS/run.py "$@" ;;
    GND|GNDR|EGND|FINDER) "$PY" -B "baseline/$task/run.py" "$@" ;;
    table-main) "$PY" -B "$C/summarize.py" "$@" ;;
    plot-main) "$PY" -B "$C/plot.py" "$@" ;;

# Section 5.4
# ./run.sh ablation --seeds 0-4 --output reruns/study
# ./run.sh table-ablation --input reruns/study
# ./run.sh plot-ablation --input reruns/study
    ablation) "$SOLVER" -B "$A/run.py" "$@" ;;
    table-ablation) "$PY" -B "$A/summarize.py" "$@" ;;
    plot-ablation) "$PY" -B "$A/plot.py" "$@" ;;

# Section 5.5 and Appendix D
# ./run.sh transport --seeds 0-4 --output reruns/study
# ./run.sh table-transport --input reruns/study
# ./run.sh plot-transport --input reruns/study
    transport) "$SOLVER" -B "$T/run.py" "$@" ;;
    table-transport) "$PY" -B "$T/summarize.py" "$@" ;;
    plot-transport) "$PY" -B "$T/plot.py" "$@" ;;

# Appendix E: ten settings, plus SCORR seed 0 from the main comparison
# ./run.sh sensitivity --seed 0 --output reruns/study
# ./run.sh table-sensitivity --input reruns/study
# ./run.sh plot-sensitivity --input reruns/study
    sensitivity) "$SOLVER" -B "$E/run.py" "$@" ;;
    table-sensitivity) "$PY" -B "$E/summarize.py" "$@" ;;
    plot-sensitivity) "$PY" -B "$E/plot.py" "$@" ;;

# Combined batch: alternative to separate main, AT-ILS and ablation runs
# ./run.sh multiseed --list
# ./run.sh multiseed --output reruns/batch
# ./run.sh multiseed --output reruns/batch --resume
# ./run.sh multiseed --include-sensitivity --output reruns/extended
    multiseed) "$SOLVER" -B -m scorr.batch multiseed "$@" ;;
    help|-h|--help) sed -n 's/^# \.\/run\.sh /  /p' run.sh ;;
    *) printf 'Unknown command: %s. See ./run.sh help\n' "$task" >&2; exit 2 ;;
esac
