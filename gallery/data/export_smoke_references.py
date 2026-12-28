"""Laboratory smoke spectra to set beside the PMF factors (app/src/charts/pmf/SmokeShapes.tsx).

    uv run --no-sync python gallery/data/export_smoke_references.py --lab FOLDER

FOLDER holds two public sets, both CC BY 4.0 and FTIR on Teflon filters with their authors' baselines:
Yazdani et al. (2021), https://doi.org/10.5281/zenodo.4882967, one spectrum per chamber run
(FTIR_baseline_corrected_blanksubtracted_spectra.csv, Experiments_information.csv), and Li et al. (2024),
https://doi.org/10.5281/zenodo.10970006, the mean per stove fuel and test phase (Mean_Spectra.csv).
Writes app/src/lib/smokeReferences.json on the channels the PMF model reads, every 8 cm-1. Each spectrum peaks at 1000.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GRID = np.concatenate([np.arange(4000, 2499, -8), np.arange(2296, 1519, -8)]).astype(float)
PHASES = {'CS': 'Cold start', 'HS': 'Hot start', 'SIM': 'Simmer'}


def scale(wn, y):
    order = np.argsort(wn)
    v = np.maximum(np.interp(GRID, np.asarray(wn)[order], np.nan_to_num(np.asarray(y)[order])), 0)
    return [int(x) for x in np.rint(1000 * v / v.max())]


def chamber(folder):
    with open(folder / 'Experiments_information.csv', encoding='utf-8-sig') as f:
        kinds = {r['Filter Name'].replace('PSI', 'PSI_'): r['Experiment ID'] for r in csv.DictReader(f) if r['Filter Name']}
    with open(folder / 'FTIR_baseline_corrected_blanksubtracted_spectra.csv') as f:
        head, *body = csv.reader(f)
    values = np.array([[float(v) if v not in ('', 'NA', 'NaN') else np.nan for v in r] for r in body])
    out = {}
    for j, name in enumerate(head):
        if name in kinds:
            fuel, _, phase = kinds[name].split()
            runs = out.setdefault(('Fresh ' if phase == 'Primary' else 'Aged ') + fuel.lower() + ' smoke', [])
            runs.append(dict(name='Run ' + str(len(runs) + 1), y=scale(values[:, 0], values[:, j])))
    return out


def stoves(folder):
    raw = {}
    with open(folder / 'Mean_Spectra.csv') as f:
        for r in csv.DictReader(f):
            raw.setdefault((r['Fuel Type'], r['Phase']), []).append((float(r['Wavenumber (cm-1)']), float(r['mean'])))
    out = {}
    for (fuel, phase), pts in sorted(raw.items()):
        out.setdefault(fuel.capitalize() + ' stove smoke', []).append(dict(name=PHASES[phase], y=scale(*np.array(pts).T)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=ROOT / 'gallery/app/src/lib/smokeReferences.json')
    a = ap.parse_args()
    found = {**chamber(a.lab), **stoves(a.lab)}
    order = ['Fresh wood smoke', 'Aged wood smoke', 'Red oak stove smoke', 'Charcoal stove smoke', 'Kerosene stove smoke', 'Fresh coal smoke', 'Aged coal smoke']
    assert sorted(order) == sorted(found), sorted(found)
    a.out.write_text(json.dumps(dict(grid=[int(v) for v in GRID], smokes=[dict(label=k, runs=found[k]) for k in order]), separators=(',', ':')) + '\n')
    print({k: [r['name'] for r in found[k]] for k in order}, a.out.stat().st_size)


if __name__ == '__main__':
    main()
