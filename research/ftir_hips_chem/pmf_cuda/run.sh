#!/usr/bin/env bash
# Run the reference check, screen, report and confirm every qualifying pair.
set -euo pipefail
umask 077
if [[ $# -lt 2 || $# -gt 3 || ! ${3:-1} =~ ^([1-9][0-9]?|100)$ ]]; then
    echo 'Usage: bash run.sh INPUT.npz OUTPUT_DIRECTORY [1..100]' >&2
    exit 2
fi
area=$(cd "$(dirname "$0")/.." && pwd)
script="$area/workflows/pmf_exploratory/published_checks/14_every_blank_set.py"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -u "$script" status "$1" "$2"
python -u "$script" check "$1" --engine cuda
python -u "$script" run "$1" "$2" --engine cuda --parts "${3:-1}"
python -u "$script" status "$1" "$2"
python -u "$script" report "$1" "$2" >/dev/null
python -u "$script" confirm "$1" "$2" --engine cuda --all-close
echo "Check report.md and the full-grid results in $2"
