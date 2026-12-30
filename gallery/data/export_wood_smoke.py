"""How much of the band near 1515 cm-1 is the narrow lignin peak of wood smoke, by site and calendar month.

    uv run --no-sync python gallery/data/export_wood_smoke.py --lab FOLDER

Reads only published files: the raw scans of export_spartan_scans.py, and in FOLDER the laboratory spectra of
Yazdani et al. (2021), https://doi.org/10.5281/zenodo.4882967 (FTIR_raw_spectra.csv, Experiments_information.csv,
CC BY 4.0). Writes app/src/lib/woodSmoke.json: means of at least MIN_FILTERS filters, never one filter's values.

For each group, the mean PM2.5 scan minus the site's mean field blank is fitted from 1476 to 1552 cm-1 with a quadratic
background, a narrow peak (1515, sigma 7, the shape of fresh wood smoke) and a broad hump (1526, sigma 15, the shape
at sites without the peak). The share is narrow / (narrow + broad). Ranges are 5 to 95 % over resampled filters and blanks.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_spartan_network import ROOT  # noqa: E402
from spectrum_codec import decode  # noqa: E402

GRID = np.arange(1476.0, 1552.5, 2.0)
NARROW, BROAD = (1515, 7), (1526, 15)
MIN_FILTERS, MIN_BLANKS, DRAWS = 4, 2, 1000
MIN_FIT = 0.7  # below this the two shapes do not describe the bump, and no share is given
# Checked by hand in the study: a flat archived scan and one across a hole in the record (app/src/lib/publicScans.ts)
BY_HAND = {'ETAD-0037', 'ETAD-0158'}

_x = (GRID - 1514) / 38
BACKGROUND = np.vander(_x, 3)
DESIGN = np.column_stack([BACKGROUND] + [np.exp(-.5 * ((GRID - c) / s) ** 2) for c, s in (BROAD, NARROW)])
SOLVE = np.linalg.pinv(DESIGN)
FLATTEN = np.eye(len(GRID)) - BACKGROUND @ np.linalg.pinv(BACKGROUND)


def share(broad, narrow):
    broad, narrow = np.maximum(broad, 0), np.maximum(narrow, 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return 100 * narrow / (broad + narrow)


def measure(y):
    """Share (%), narrow height, and how much of the bump above the quadratic the two shapes explain."""
    b = SOLVE @ y
    bump = FLATTEN @ y
    left = y - DESIGN @ b
    return float(share(b[3], b[4])), float(b[4]), float(1 - left @ left / (bump @ bump))


def group(scans, blanks, rng):
    """One site or site-month. Heights are in thousandths of absorbance."""
    y = scans.mean(0) - blanks.mean(0)
    value, height, fit = measure(y)
    a, b = scans @ SOLVE[3:].T, blanks @ SOLVE[3:].T
    draws = np.array([a[rng.integers(len(a), size=len(a))].mean(0) - b[rng.integers(len(b), size=len(b))].mean(0)
                      for _ in range(DRAWS)])
    lo, hi = np.nanpercentile(share(*draws.T), [5, 95])
    ok = fit >= MIN_FIT
    return dict(n=len(scans), share=round(value) if ok else None, lo=round(lo) if ok else None, hi=round(hi) if ok else None,
                height=round(1000 * height, 2), shape=[round(float(v), 2) for v in 1000 * (FLATTEN @ y)])


def site_scans(data, site, pm10, ids=False):
    """PM2.5 scans with their months (or filter IDs), and field blanks, on GRID. The pack holds accepted scans only."""
    def read(path):
        return gzip.decompress((data / path).read_bytes())
    native, pack = json.loads(read(site['native'])), read(site['scans'])
    dropped = BY_HAND | pm10 | {r['id'] for r in json.loads(read(site['filters']))['rows'] if r['excluded']}
    size = struct.unpack('<I', pack[:4])[0]
    header, body = json.loads(pack[4:4 + size]), pack[4 + size:]
    scans, months, blanks = [], [], []
    for base, entry in native['spectra'].items():
        if base in dropped:
            continue
        for a in entry['analyses']:
            trace = header.get(a['analysis_id'])
            if not trace or (a['filter_type'] == 'PM2.5' and not a['date']):
                continue
            wn = np.linspace(a['first'], a['last'], a['n'])[:trace['n']]
            y = np.interp(GRID, wn[::-1], decode(body, trace, trace['offset'])[::-1])
            if a['filter_type'] == 'FB':
                blanks.append(y)
            else:
                scans.append(y)
                months.append(base if ids else int(a['date'][5:7]))
    return np.array(scans), np.array(months), np.array(blanks)


def laboratory(folder):
    """Each chamber experiment on its own: the filters were not blank corrected, and a quadratic absorbs the filter."""
    with open(folder / 'Experiments_information.csv', encoding='utf-8-sig') as f:
        kinds = {r['Filter Name'].replace('PSI', 'PSI_'): r['Experiment ID'] for r in csv.DictReader(f) if r['Filter Name']}
    with open(folder / 'FTIR_raw_spectra.csv') as f:
        table = list(csv.reader(f))
    values = np.array(table[1:], float)
    order = np.argsort(values[:, 0])
    out = {}
    for j, name in enumerate(table[0]):
        if name in kinds:
            y = np.interp(GRID, values[order, 0], values[order, j])
            fuel, _, phase = kinds[name].split()
            out.setdefault(('Fresh ' if phase == 'Primary' else 'Aged ') + fuel.lower() + ' smoke', []).append(y)
    rows = []
    for label, ys in out.items():
        shares = [measure(y)[0] for y in ys]
        shape = FLATTEN @ np.mean(ys, 0)
        rows.append(dict(label=label, n=len(ys), lo=round(min(shares)), hi=round(max(shares)),
                         shape=[round(float(v), 2) for v in 1000 * shape]))
    return sorted(rows, key=lambda r: (r['label'].split()[1] != 'wood', r['label'].startswith('Aged')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=ROOT / 'gallery/app/public/data')
    ap.add_argument('--out', type=Path, default=ROOT / 'gallery/app/src/lib/woodSmoke.json')
    a = ap.parse_args()
    pm10 = set(json.loads((a.data / 'non_pm25_filters.json').read_text())['ids'])
    rng, sites = np.random.default_rng(20261228), []
    for site in json.loads((a.data / 'spartan_network/index.json').read_text())['sites']:
        if 'scans' not in site:
            continue
        scans, months, blanks = site_scans(a.data, site, pm10)
        if len(scans) < MIN_FILTERS or len(blanks) < MIN_BLANKS:
            print(site['code'], 'left out:', len(scans), 'filters,', len(blanks), 'blanks')
            continue
        by_month = [group(scans[months == m], blanks, rng) if (months == m).sum() >= MIN_FILTERS else None for m in range(1, 13)]
        sites.append(dict(site=site['code'], blanks=len(blanks), year=group(scans, blanks, rng), months=by_month))
    sites.sort(key=lambda s: -(s['year']['share'] if s['year']['share'] is not None else -1))
    lab = laboratory(a.lab)
    limit = max(r['hi'] for r in lab if 'coal' in r['label'])
    a.out.write_text(json.dumps(dict(grid=[int(v) for v in GRID], limit=limit, lab=lab, sites=sites), separators=(',', ':')) + '\n')
    for r in lab:
        print(r['label'], r['n'], r['lo'], r['hi'])
    for s in sites:
        y = s['year']
        print(s['site'], y['n'], s['blanks'], y['share'], f"({y['lo']}-{y['hi']})", y['height'], '|',
              ' '.join('.' if m is None else '-' if m['share'] is None else str(m['share']) + '*' * (m['lo'] > limit) for m in s['months']))


if __name__ == '__main__':
    main()
