"""What each part of the infrared spectrum tells about each species on the Addis filters (app/src/charts/pmf/BandSkill.tsx).

    uv run --no-sync python gallery/data/export_spectral_methods.py

Reads only files the gallery publishes. A score is the held-out R2 of ridge regression on the second derivative of the raw
scan inside one window, over months the fit never saw, averaged over three ways of dealing the months into six folds.
`all` is the plain score; `beyond` is the share of the error left by PM2.5 mass and filter lot that the window removes.

The second file holds the gypsum band at 3544 cm-1 for every SPARTAN PM2.5 filter (app/src/charts/pmf/Gypsum.tsx): its height
over the line between its shoulders, less the mean of all field blanks, in 1e-4 absorbance, with calcium in µg on the filter.
Writes app/src/lib/bandSkill.json and app/src/lib/gypsum.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for name in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(name, '1')
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/ftir_hips_chem/scripts'))
from spectral_methods import GRID, WINDOWS, clipped, gypsum_site, held_out, load_addis, second_derivative, site_codes  # noqa: E402

SPECIES = [('Silicon', 'Dust'), ('Aluminum', 'Dust'), ('Iron', 'Dust'), ('Titanium', 'Dust'), ('Calcium (element)', 'Dust'), ('Manganese', 'Dust'),
           ('Sulfate', 'Ions'), ('Ammonium', 'Ions'), ('Nitrate', 'Ions'), ('Chlorine', 'Ions'), ('Potassium', 'Ions'),
           ('HIPS BC', 'Carbon'), ('Zinc', 'Metals'), ('Lead', 'Metals'), ('Copper', 'Metals')]
SEEDS = 3


def score(field):
    a = load_addis()
    sharp, y, mass = second_derivative(a.raw), clipped(a.load[field].to_numpy(float)), a.load['PM2.5 mass'].to_numpy(float)
    lot = np.array([a.lot == v for v in np.unique(a.lot)[1:]], float).T
    known = np.c_[np.nan_to_num(mass), lot]
    parts = [slice(None)] + [(GRID >= lo) & (GRID < hi) for lo, hi in zip(WINDOWS, WINDOWS[1:])]
    runs = {key: np.array([[held_out(sharp[:, p], y, a.month, s, given) for p in parts] for s in range(SEEDS)]) for key, given in (('all', None), ('beyond', np.c_[mass, lot]))}
    shuffled = np.mean([held_out(sharp, np.random.default_rng(s).permutation(y), a.month, s) for s in range(SEEDS)])
    out = {'n': int((np.isfinite(y) & np.isfinite(mass)).sum()), 'known': np.mean([held_out(known, np.where(np.isfinite(mass), y, np.nan), a.month, s) for s in range(SEEDS)]), 'shuffled': shuffled}
    for key, r in runs.items():
        out[key] = {'whole': r[:, 0].mean(), 'windows': r[:, 1:].mean(0).tolist(), 'spread': (r[:, 1:].max(0) - r[:, 1:].min(0)).tolist()}
    return out


def rounded(v):
    return {k: rounded(x) for k, x in v.items()} if isinstance(v, dict) else [rounded(x) for x in v] if isinstance(v, list) else v if isinstance(v, int) else round(float(v), 3)


def gypsum(pool):
    d = pd.concat(pool.map(gypsum_site, site_codes()))
    zero, noise = d[d.blank].g3544.mean(), d[d.blank].g3544.std()
    d = d[~d.blank].sort_values(['site', 'date', 'id'])
    sites = [{'code': c, 'name': q['name'].iloc[0], 'id': q.id.tolist(), 'date': q.date.str[:10].tolist(),
              'height': [round(float(v), 2) for v in q.g3544 - zero], 'calcium': [None if np.isnan(v) else round(float(v), 2) for v in q['Calcium (element)']],
              'agree': round(float(q.g3544.corr(q.g2112, method='spearman')), 2)} for c, q in d.groupby('site')]
    path = ROOT / 'gallery/app/src/lib/gypsum.json'
    path.write_text(json.dumps({'noise': round(float(noise), 3), 'sites': sites}, separators=(',', ':'), ensure_ascii=False) + '\n')
    print(path, path.stat().st_size, 'filters', len(d), 'noise', noise)
    for s in sorted(sites, key=lambda s: -np.median(s['height']))[:8]:
        print(s['name'], len(s['id']), np.median(s['height']), np.mean(np.array(s['height']) > 5 * noise).round(2))


def main():
    a = load_addis()
    with ProcessPoolExecutor(6) as pool:
        gypsum(pool)
        rows = [{'field': f, 'group': g, **rounded(r)} for (f, g), r in zip(SPECIES, pool.map(score, [f for f, _ in SPECIES]))]
    keep = GRID >= 504
    out = {'filters': len(a.ids), 'blanks': len(a.blank_raw), 'windows': WINDOWS, 'species': rows,
           'spectrum': {'wn': GRID[keep].astype(int).tolist(), 'raw': [round(float(v), 4) for v in (a.raw.mean(0) - a.raw.min())[keep]],
                        'corrected': [round(float(v), 5) for v in a.vibes.mean(0)[keep]]}}
    path = ROOT / 'gallery/app/src/lib/bandSkill.json'
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    for r in rows:
        print(r['field'].ljust(18), r['n'], 'mass and lot', r['known'], 'whole', r['all']['whole'], r['beyond']['whole'], 'shuffled', r['shuffled'],
              'best', sorted(zip(r['beyond']['windows'], WINDOWS), reverse=True)[:3])
    print(path, path.stat().st_size)


if __name__ == '__main__':
    main()
