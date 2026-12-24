#!/usr/bin/env bash
# Use an existing private bucket. The default only renders the job configuration.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 || ! $1 =~ ^[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$ ||
      ! ${2:-1} =~ ^([1-9][0-9]?|100)$ || ${3:-} != "" && ${3:-} != --submit ]]; then
    echo 'Usage: bash hf_job.sh OWNER/BUCKET [1..100] [--submit]' >&2
    exit 2
fi
parts=${2:-1}
timeout=2h
if [[ $parts == 1 ]]; then timeout=10m; fi
mode=(--dry-run)
if [[ ${3:-} == --submit ]]; then mode=(--detach); fi
rev=$(git -C "$(dirname "$0")" rev-parse --verify HEAD)
# Fetch the published commit only. Do not upload the local checkout or forward a Hub token.
uvx --from huggingface-hub==2.8.0 hf jobs run "${mode[@]}" \
    --flavor a100-large --timeout "$timeout" --attempts 1 --name "pmf-addis-$parts" \
    --volume "hf://buckets/$1:/pmf:rw" --env "REV=$rev" --env "PARTS=$parts" \
    python:3.11-bookworm bash -eu -c '
    test -s /pmf/pmf_blank_sets_input.npz || { echo "Missing private input" >&2; exit 1; }
    mkdir /tmp/solver
    cd /tmp/solver
    git init -q
    git remote add origin https://github.com/ahzs645/aethmodular.git
    git fetch --quiet --depth=1 --filter=blob:none origin "$REV"
    area=research/ftir_hips_chem
    checks=$area/workflows/pmf_exploratory/published_checks
    git checkout -q FETCH_HEAD -- src/__init__.py src/core src/pmf/{__init__,solver}.py \
        "$area"/pmf_cuda "$area"/pmf_rust/native.py "$checks"/{14_every_blank_set,blank_runs}.py
    python -m pip install -q --only-binary=:all: -r "$area/pmf_cuda/requirements.txt"
    bash "$area/pmf_cuda/run.sh" /pmf/pmf_blank_sets_input.npz /pmf/results "$PARTS"
'
