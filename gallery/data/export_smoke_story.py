"""The bonfire night and the wind roses of the Every filter view (app/src/charts/pmf/SmokeAddis.tsx).

    uv run --no-sync python gallery/data/export_smoke_story.py --scores contributions.csv

Reads the public scans, filter tables, hourly black carbon and hourly wind, and in --scores the `pmf batch` factor
amounts. Writes app/src/lib/smokeStory.json: sorted lists without filter IDs, one named night (ETAD-0121, whose
published factors are public already) and means by wind direction.

Factors are compared with their own month's mean, so a shared season cannot make a link. Ranges are 5 to 95 % over
resampled months.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_wood_smoke as lignin  # noqa: E402
from export_spartan_network import ROOT  # noqa: E402

SITE, NIGHT = 'ETAD', 'ETAD-0121'
FACTORS = {'wood': 'wood_burning_ug_m3', 'charcoal': 'charcoal_ug_m3'}
SECTORS, DRAWS = 8, 1000


def filters(data, scores):
    """One row per filter: lignin peak height per m3 of air, potassium, factor amounts and its month."""
    site = next(s for s in json.loads((data / 'spartan_network/index.json').read_text())['sites'] if s['code'] == SITE)
    pm10 = set(json.loads((data / 'non_pm25_filters.json').read_text())['ids'])
    scans, ids, blanks = lignin.site_scans(data, site, pm10, ids=True)
    rows = {r['id']: r for r in json.loads(gzip.decompress((data / site['filters']).read_bytes()))['rows']}
    height = (scans - blanks.mean(0)) @ lignin.SOLVE[4]
    t = pd.DataFrame(dict(lignin=1e4 * height), index=ids)
    t = t[~t.index.duplicated()]
    t['lignin'] /= [rows[i].get('Sampled volume') or np.nan for i in t.index]
    t['potassium'] = [rows[i].get('Potassium') for i in t.index]
    c = pd.read_csv(scores)
    c = c[c.filter_id.str.startswith(SITE)]
    c.index = c.filter_id.str.replace(r'-\d+$', '', regex=True)
    t = t.join(c[~c.index.duplicated()][list(FACTORS.values())].rename(columns={v: k for k, v in FACTORS.items()}))
    windows = json.loads((data / 'weather/filters.json').read_text())['windows']
    t['start'] = pd.to_datetime([windows.get(i, [None])[0] for i in t.index]).floor('h')
    t = t[t.start.notna()]
    t['month'] = t.start.dt.strftime('%Y-%m')
    return t


def resampled(t, f, rng):
    """f(rows) and its range over resampled months."""
    groups = list(t.groupby('month').indices.values())
    draws = [f(np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])) for _ in range(DRAWS)]
    v, lo, hi = f(np.arange(len(t))), *np.nanpercentile(draws, [5, 95], axis=0)
    return [dict(mid=round(float(a), 2), lo=round(float(b), 2), hi=round(float(c), 2)) for a, b, c in zip(v, lo, hi)]


def rose(t, wind, rng):
    """Mean of each factor by where the wind blew from, hours counted, as a multiple of the month's mean."""
    speeds = len(wind['speed_edges'])
    hours = np.zeros((len(t), SECTORS))
    for i, code in enumerate(t.index):
        cells = wind['station'].get(code) or wind['era5'].get(code) or [0]
        for cell, h in zip(cells[1::2], cells[2::2]):
            hours[i, cell // speeds * SECTORS // len(wind['sectors'])] += h
    out = dict(n=int((hours.sum(1) > 0).sum()), hours=[int(v) for v in hours.sum(0)], sectors=wind['sectors'][::len(wind['sectors']) // SECTORS])
    for name in FACTORS:
        y = (t[name] / t.groupby('month')[name].transform('mean')).fillna(0).to_numpy()[:, None]
        out[name] = resampled(t, lambda i: (hours[i] * y[i]).sum(0) / hours[i].sum(0), rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=ROOT / 'gallery/app/public/data')
    ap.add_argument('--out', type=Path, default=ROOT / 'gallery/app/src/lib/smokeStory.json')
    a = ap.parse_args()
    rng, t = np.random.default_rng(20261228), filters(a.data, a.scores)
    q = json.loads((a.data / 'aethalometer/overview/hourly' / f'{SITE}.json').read_text())
    bc = pd.Series(q['IR'], index=pd.date_range(q['first'], periods=len(q['IR']), freq='h'), dtype=float) / 1000
    start = t.start[NIGHT]
    shown = bc[start.normalize() - pd.Timedelta(days=3):start.normalize() + pd.Timedelta(days=4)]
    evenings = bc[bc.index.hour >= 18].groupby(lambda d: d.date()).agg(['max', 'count'])
    evenings = evenings[evenings['count'] >= 4]['max']
    strip = lambda name: [round(float(v), 2) for v in t[name].dropna().sort_values()]  # noqa: E731
    published = next(r for r in json.loads((a.data / 'pmf.json').read_text())['rows'] if r['id'] == NIGHT)['fraction']
    night = dict(first=shown.index[0].isoformat(), bc=[None if np.isnan(v) else round(float(v), 1) for v in shown], start=start.isoformat(),
                 lignin=dict(value=round(float(t.lignin[NIGHT]), 2), all=strip('lignin')), potassium=dict(value=float(t.potassium[NIGHT]), all=strip('potassium')),
                 published={k: round(100 * v) for k, v in published.items()},
                 evening=dict(rank=int((evenings > evenings[start.date()]).sum()) + 1, n=len(evenings)))
    wind = json.loads((a.data / 'weather/wind.json').read_text())
    out = dict(night=night, rose=rose(t, wind, rng))
    a.out.write_text(json.dumps(out, separators=(',', ':'), allow_nan=False) + '\n')
    print(len(t), 'filters;', night['evening'], [(k, night[k]['value'], night[k]['all'][-3:], len(night[k]['all'])) for k in ('lignin', 'potassium')])
    for name in FACTORS:
        print(name, [tuple(v.values()) for v in out['rose'][name]])
    print(out['rose']['hours'], a.out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
