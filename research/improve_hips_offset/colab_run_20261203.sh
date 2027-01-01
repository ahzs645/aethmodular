#!/usr/bin/env bash
# The 3 Dec 2026 checks that need Drive data, for a Colab runtime (docs/notes/colab-runsheet-2026-12-03.md).
# Expects: the repository unpacked at $REPO (default /content/aethmodular) and Drive mounted at /content/drive
# (`colab drivemount`). Writes everything to /content/out_20261203 and a tarball beside it.
set -euo pipefail
REPO=${REPO:-/content/aethmodular}
OUT=/content/out_20261203
mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1

export AETHMODULAR_DRIVE_ROOT=${AETHMODULAR_DRIVE_ROOT:-/content/drive/MyDrive}
# The SPARTAN HIPS network bundle (field blanks, lots); export_spartan_filter_checks.BUNDLE_ON_DRIVE is the Mac layout.
export AETHMODULAR_SPARTAN_HIPS_BUNDLE=${AETHMODULAR_SPARTAN_HIPS_BUNDLE:-"$AETHMODULAR_DRIVE_ROOT/New Folder With Items/oct/spartan_hips_network_20261019_074717"}
cd "$REPO"

echo "== 1. environment"
command -v uv >/dev/null || pip install -q uv
uv sync --python 3.13 --extra vibes -q
uv run --no-sync aeth doctor || true

echo "== 2. what the rebuild can see (look for 'missing: Drive:' under aeth-loading-k)"
uv run --no-sync aeth gallery plan 2>&1 | grep -A3 -E "aeth-loading-k|spartan-curve|hips-ceiling-evidence" || true

echo "== 3. rebuild the minute-window aethalometer export and the two that read it"
uv run --no-sync aeth gallery rebuild --only aeth-loading-k spartan-curve hips-ceiling-evidence

echo "== 4. season test with the minute windows (part B --minute)"
uv run --no-sync python research/improve_hips_offset/ceiling_season_test_20261203.py --minute | tee "$OUT/ceiling_season_test.txt"
cp research/improve_hips_offset/output/ceiling_season_test_20261203.json "$OUT/"

echo "== 5. Beijing HIPS blanks and lots"
if [ -f "$AETHMODULAR_SPARTAN_HIPS_BUNDLE/spartan_Filters.csv" ]; then
  uv run --no-sync python research/improve_hips_offset/beijing_hips_lots_20261203.py | tee "$OUT/beijing_hips_lots.txt"
  cp research/improve_hips_offset/output/beijing_hips_lots_20261203.json "$OUT/"
else
  echo "SKIPPED: no spartan_Filters.csv under $AETHMODULAR_SPARTAN_HIPS_BUNDLE; find the folder named spartan_hips_network_20261019_* on Drive and rerun with that path"
fi

echo "== 6. the refreshed exports, for the gallery"
cp gallery/app/public/data/experimental/{aeth_loading_k,spartan_curve,hips_ceiling_evidence}.json "$OUT/" 2>/dev/null || true
tar -czf /content/out_20261203.tgz -C /content out_20261203
echo "done: /content/out_20261203.tgz"
