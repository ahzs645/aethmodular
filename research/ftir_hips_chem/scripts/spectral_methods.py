"""Ways to read the Addis infrared spectra, each scored on filters it has not seen.

Reads only files the gallery publishes, so every number can be rebuilt from a clone. Used by
spectral_methods_20261228.ipynb and gallery/data/export_spectral_methods.py.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, nnls
from scipy.signal import find_peaks, savgol_filter

DATA = Path(__file__).resolve().parents[3] / 'gallery/app/public/data'
GRID = np.arange(424., 3997., 4.)
# edges of the windows, chosen by band assignment before scoring, cm-1
WINDOWS = [424, 640, 780, 900, 1000, 1120, 1280, 1400, 1500, 1580, 1680, 1800, 2300, 2400, 2700, 3000, 3200, 3400, 3600, 3720, 3996]
DUST = {'Aluminum': 2.2, 'Silicon': 2.49, 'Calcium (element)': 1.63, 'Iron': 2.42, 'Titanium': 1.94}  # IMPROVE soil equation
SULFATE = 1.375  # ammonium sulfate per sulfate


@dataclass
class Addis:
    """Spectra on GRID, one row per filter; `air` is NaN under 1425 cm-1. `load` is µg on the filter."""
    ids: np.ndarray
    date: pd.DatetimeIndex
    month: np.ndarray
    raw: np.ndarray
    air: np.ndarray
    vibes: np.ndarray
    lot: np.ndarray
    load: pd.DataFrame
    blank_raw: np.ndarray
    blank_vibes: np.ndarray


def _json(path):
    body = (DATA / path).read_bytes()
    return json.loads(gzip.decompress(body) if body[:2] == b'\x1f\x8b' else body)


def _trace(body, t):
    n, offset = t['n'], t['offset']
    planes = np.frombuffer(body, np.uint8, 4 * n, offset).reshape(4, n).astype(np.uint32)
    step = (planes[0] | planes[1] << 8 | planes[2] << 16 | planes[3] << 24).astype(np.int32)
    return np.cumsum(step.astype(np.int64)) * t['step']


def _on_grid(wn, y):
    """Falling wavenumbers onto GRID; NaN outside the trace."""
    return np.interp(GRID, wn[::-1], y[::-1], left=np.nan, right=np.nan)


def load_addis() -> Addis:
    """Addis PM2.5 filters with one accepted scan, a volume and two blanks of their lot: the 245 of the public PMF."""
    index = _json('spartan_network/index.json')
    site = next(s for s in index['sites'] if s['code'] == 'ETAD')
    vibes_grid = index['baselines']['vibes']['grid']
    native, rows = _json(site['native']), {r['id']: r for r in _json(site['filters'])['rows']}
    found = {}
    for entry in native['spectra'].values():
        for a in entry['analyses']:
            if a['qc'] == '1' and not a['invalid_points'] and a.get('series') and a['filter_type'] in ('PM2.5', 'FB') and a.get('lot'):
                found.setdefault(a['filter_id'], []).append((entry['file'], a))
    keep, blank = [], []
    by_hand = {'ETAD-0037', 'ETAD-0158'}  # publicScans.ts: flat archived scan, hole in the laboratory record
    for fid, scans in sorted(found.items()):
        base, (file, a) = fid[:9], scans[0]
        row = rows.get(base)
        if len(scans) > 1 or base in by_hand or (row and row['excluded']):
            continue
        if a['filter_type'] == 'PM2.5' and not (row and row.get('Sampled volume') and a['date']):
            continue
        body = gzip.decompress((DATA / file).read_bytes())
        wn = np.linspace(a['first'], a['last'], a['n'])
        raw, base_line = _trace(body, a['series']['raw']), a['series']['airspec_baseline']
        start, line = base_line.get('start', 0), _trace(body, base_line)
        span = slice(start, start + len(line))
        vib = _trace(body, a['series']['vibes_corrected'])
        vwn = np.linspace(vibes_grid['first'], vibes_grid['last'], len(vib))
        (blank if a['filter_type'] == 'FB' else keep).append(
            (base, row, a['lot'], _on_grid(wn, raw), _on_grid(wn[span], raw[span] - line), _on_grid(vwn, vib)))
    lots = pd.Series([b[2] for b in blank]).value_counts()
    keep = sorted((k for k in keep if lots.get(k[2], 0) >= 2), key=lambda k: (k[1]['date'], k[0]))
    table = pd.DataFrame([k[1] for k in keep]).set_index('id')
    date = pd.to_datetime(table['date'])
    volume = table['Sampled volume'].to_numpy(float)
    load = table.select_dtypes('number').drop(columns=['Sampled volume']).mul(volume, axis=0)
    stack = lambda group, i: np.array([g[i] for g in group])
    return Addis(table.index.to_numpy(), pd.DatetimeIndex(date), date.dt.strftime('%Y-%m').to_numpy(), stack(keep, 3), stack(keep, 4),
                 stack(keep, 5), stack(keep, 2), load, stack(blank, 3), stack(blank, 5))


def month_folds(month, seed, folds=6):
    """A fold number per filter; the filters of one month always stay together."""
    order = np.random.default_rng(seed).permutation(np.unique(month))
    return np.array([np.where(order == m)[0][0] % folds for m in month])


def _ridge(gram, y, cross, strength):
    return cross @ np.linalg.solve(gram + strength * np.trace(gram) / len(gram) * np.eye(len(gram)), y - y.mean()) + y.mean()


def held_out(x, y, month, seed=0, given=None, strengths=np.logspace(-6, 2, 9)):
    """R2 of ridge regression on months it never saw. The strength is chosen inside the training months.

    With `given` (columns known without the spectrum, here PM2.5 and filter lot) those are fitted first, in the training months, and the score
    is the share of the error they leave that the spectrum removes.
    """
    given = None if given is None else np.asarray(given, float).reshape(len(y), -1)
    ok = np.isfinite(y) if given is None else np.isfinite(y) & np.isfinite(given).all(1)
    given = None if given is None else given[ok]
    x, y = x[ok], y[ok]
    folds, guess, target = month_folds(month[ok], seed), np.zeros(len(y)), np.zeros(len(y))
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        known = np.ones((len(y), 1)) if given is None else np.c_[np.ones(len(y)), given]
        clear = lambda v: v - known @ np.linalg.lstsq(known[train], v[train], rcond=None)[0]
        left, z = clear(y), clear(x)
        target[test] = left[test]
        a = z[train]
        gram, cross, own, inner = a @ a.T, z[test] @ a.T, left[train], folds[train]
        error = np.zeros(len(strengths))
        for g in np.unique(inner):
            i, j = inner != g, inner == g
            for k, s in enumerate(strengths):
                error[k] += ((_ridge(gram[np.ix_(i, i)], own[i], gram[np.ix_(j, i)], s) - own[j]) ** 2).sum()
        guess[test] = _ridge(gram, own, cross, strengths[error.argmin()])
    return 1 - ((guess - target) ** 2).sum() / ((y - y.mean()) ** 2 if given is None else target ** 2).sum()


def clipped(y):
    """The target with its outer 1 % pulled in, so one filter cannot decide a score."""
    return np.clip(y, *np.nanpercentile(y, [1, 99]))


def second_derivative(x):
    """Minus the second derivative: sharp bands stay, the filter's slow slope goes."""
    return -savgol_filter(x, 9, 3, deriv=2, axis=-1)


def ingredients(a: Addis, parts=('Sulfate', 'Dust', 'Potassium', 'Black carbon', 'Rest')):
    """µg on the filter of each measured ingredient. `Rest` is the weighed mass less sulfate, dust and black carbon."""
    c = a.load
    full = pd.DataFrame({'Sulfate': SULFATE * c['Sulfate'], 'Dust': sum(k * c[s] for s, k in DUST.items()), 'Potassium': c['Potassium'], 'Black carbon': c['HIPS BC']})
    full['Rest'] = c['PM2.5 mass'] - full['Sulfate'] - full['Dust'] - full['Black carbon']
    ok = full.notna().all(axis=1).to_numpy()
    return full[list(parts)].clip(lower=0), ok


def ingredient_shapes(amounts, spectra):
    """Absorbance per µg of each ingredient at every wavenumber, none below zero."""
    return np.array([nnls(amounts, y)[0] for y in spectra.T]).T


def ingredient_score(amounts, spectra, month, seed=0):
    """How much of the filter-to-filter difference the ingredients predict in unseen months."""
    folds, guess = month_folds(month, seed), np.zeros_like(spectra)
    for f in np.unique(folds):
        guess[folds == f] = amounts[folds == f] @ ingredient_shapes(amounts[folds != f], spectra[folds != f])
    return 1 - ((spectra - guess) ** 2).sum() / ((spectra - spectra.mean(0)) ** 2).sum()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def twins(shapes, date, apart=45):
    """For every filter the most similar other one sampled more than `apart` days away."""
    day = (date - date.min()).days.to_numpy()
    far = np.abs(day[:, None] - day[None]) > apart
    u = unit(shapes)
    d = np.sqrt(np.clip(2 - 2 * u @ u.T, 0, None))
    return np.where(far, d, np.inf).argmin(1), far


def twin_difference(value, twin, far, date):
    """Mean rank difference between twins, and between filters of the same time of year, against any two filters (1)."""
    y = pd.Series(value).rank(pct=True).to_numpy()
    doy = date.dayofyear.to_numpy()
    gap = np.abs(doy[:, None] - doy[None])
    season = far & (np.minimum(gap, 365 - gap) < 20)
    diff = np.abs(y[:, None] - y[None])
    own = [np.nanmean(diff[i][season[i]]) for i in range(len(y)) if np.isfinite(y[i]) and np.isfinite(diff[i][season[i]]).any()]
    base = np.nanmean(diff[far])
    return np.nanmean(diff[np.arange(len(y)), twin]) / base, np.mean(own) / base


def bands(a: Addis, noise=20., keep=.8):
    """Peaks of the mean second derivative that stand clear of the field blanks and return in random halves of the months."""
    has = GRID >= 504  # VIBES stops at 500
    use = (GRID[has] >= 560) & (GRID[has] < 3720)
    x, sharp, blank = GRID[has][use], second_derivative(a.vibes[:, has])[:, use], second_derivative(a.blank_vibes[:, has])[:, use].std(0)
    months, rng, count = np.unique(a.month), np.random.default_rng(0), np.zeros(use.sum())
    for _ in range(60):
        half = np.isin(a.month, rng.permutation(months)[:len(months) // 2])
        at, _ = find_peaks(sharp[half].mean(0), height=noise * blank)
        count[np.unique(np.clip(at[:, None] + np.arange(-1, 2), 0, len(x) - 1))] += 1
    at, _ = find_peaks(sharp.mean(0), height=noise * blank)
    species = ['Sulfate', 'Ammonium', 'Nitrate', 'Potassium', 'Silicon', 'Iron', 'Calcium', 'HIPS BC', 'Zinc']
    out = []
    for i in at[count[at] / 60 >= keep]:
        r = {s: pd.Series(sharp[:, i]).corr(pd.Series(a.load[s].to_numpy()), method='spearman') for s in species}
        best = max(r, key=r.get)
        out.append({'band': x[i], 'over blanks': sharp[:, i].mean() / blank[i], 'follows': best, 'rank correlation': r[best]})
    return pd.DataFrame(out)


def daily_match(spectra, a, b):
    """Rank correlation of the daily amounts two sets of parts give for the same filters, parts paired best with best, lowest first."""
    amounts = [pd.DataFrame(np.array([nnls(z.T, y)[0] for y in spectra])).rank().to_numpy() for z in (a, b)]
    r = np.nan_to_num(np.corrcoef(*[m.T for m in amounts])[:len(a), len(a):])
    i, j = linear_sum_assignment(-r)
    return np.sort(r[i, j])


def two_dimensional(shapes, order, groups=20):
    """Synchronous and asynchronous correlation spectra (Noda) along any ordering of the filters."""
    q = np.array([shapes[g].mean(0) for g in np.array_split(order, groups)])
    q = q - q.mean(0)
    lag = np.subtract.outer(np.arange(groups), np.arange(groups)).T
    hilbert = np.divide(1, np.pi * lag, out=np.zeros(lag.shape), where=lag != 0)
    return q.T @ q / (groups - 1), q.T @ hilbert @ q / (groups - 1)


# Gypsum, CaSO4·2H2O: water stretches at 3545 and 3405, bends at 1621 and 1685, a combination at 2113 cm-1
GYPSUM = {3544: 28, 3404: 28, 2112: 28, 1622: 16}


def band_height(wn, y, centre, reach):
    """Height of a narrow band over the straight line between points `reach` cm-1 to each side, each a mean over 8 cm-1.

    `wn` falls. The nine points lie evenly around each centre whatever the scan's own spacing; without that the slope of
    the background leaks into the height.
    """
    at = lambda c: np.interp(c + np.arange(-4., 5.), wn[::-1], y[::-1]).mean()
    return at(centre) - (at(centre - reach) + at(centre + reach)) / 2


def gypsum_site(code):
    """The gypsum bands of every accepted PM2.5 filter and field blank of one SPARTAN site, in 1e-4 absorbance."""
    site = next(s for s in _json('spartan_network/index.json')['sites'] if s['code'] == code)
    rows, out = {r['id']: r for r in _json(site['filters'])['rows']}, {}
    for entry in _json(site['native'])['spectra'].values():
        scans = [a for a in entry['analyses'] if a['qc'] == '1' and not a['invalid_points'] and a.get('series') and a['filter_type'] in ('PM2.5', 'FB')]
        if not scans:
            continue
        body = gzip.decompress((DATA / entry['file']).read_bytes())
        for a in scans:
            base = '-'.join(a['filter_id'].split('-')[:2])
            row = rows.get(base)
            blank = a['filter_type'] == 'FB'
            if a['filter_id'] in out or not blank and (not row or row['excluded'] or not a['date']):
                continue
            wn, y = np.linspace(a['first'], a['last'], a['n']), _trace(body, a['series']['raw'])
            volume = (row or {}).get('Sampled volume')
            load = {k: row[k] * volume if not blank and volume and isinstance(row.get(k), (int, float)) else np.nan
                    for k in ('Calcium (element)', 'Silicon', 'Sulfate', 'Ammonium')}
            out[a['filter_id']] = {'site': site['code'], 'name': site['name'], 'id': base, 'date': a['date'], 'blank': blank,
                                   **{f'g{c}': 1e4 * band_height(wn, y, c, r) for c, r in GYPSUM.items()}, **load}
    return pd.DataFrame(out.values())


def site_codes():
    return [s['code'] for s in _json('spartan_network/index.json')['sites'] if s['n_ftir_analyses']]


def _nmf(x, k):
    from sklearn.decomposition import NMF
    return NMF(k, init='nndsvda', max_iter=1500, random_state=0).fit(x).components_


def _archetypes(x, k, rounds=15):
    """Parts that are themselves mixtures of real filters, found on spectra scaled to one area."""
    x = 1000 * x / x.sum(1, keepdims=True)
    parts, one = x[np.random.default_rng(0).choice(len(x), k, replace=False)], 100 * x.mean()
    mix = lambda basis, target: nnls(np.vstack([basis.T, np.full(len(basis), one)]), np.r_[target, one], maxiter=20 * len(basis))[0]
    for _ in range(rounds):
        weights = np.array([mix(parts, row) for row in x])
        parts = np.array([mix(x, row) for row in np.linalg.lstsq(weights, x, rcond=None)[0]]) @ x
    return parts


def _mcr(x, k, rounds=200):
    """Alternating least squares from the purest wavenumbers."""
    y = x / (x.mean(0) + .03 * x.mean(0).max())
    left, weight, pick = y / np.linalg.norm(y, axis=0).clip(1e-12), x.std(0) / (x.mean(0) + .03 * x.mean(0).max()), []
    for _ in range(k):
        i = int(np.argmax((left ** 2).sum(0) * weight))
        pick.append(i)
        v = left[:, i] / np.linalg.norm(left[:, i])
        left = left - np.outer(v, v @ left)
    amount = x[:, pick]
    for _ in range(rounds):
        shape = np.clip(np.linalg.lstsq(amount, x, rcond=None)[0], 0, None)
        amount = np.clip(np.linalg.lstsq(shape.T, x.T, rcond=None)[0].T, 0, None)
    return shape + 1e-12


def _ica(x, k):
    from sklearn.decomposition import FastICA
    parts = FastICA(k, random_state=0, max_iter=2000, whiten='unit-variance').fit(x).mixing_.T
    return parts * np.sign(parts.sum(1, keepdims=True))


SPLITS = {'PMF-like (NMF)': _nmf, 'Archetypes': _archetypes, 'MCR-ALS': _mcr, 'ICA': _ica}


def split_repeats(name, k, repeats=4):
    """Median over random halves of the months: rank correlation of the daily amounts from each half's parts, weakest part first."""
    a = load_addis()
    use = (GRID >= 1524) & (GRID < 3720) & ~((GRID > 2296) & (GRID < 2504))
    x = np.clip(a.air[:, use][:, ::2], 0, None)
    x, months, rng = x / x.std(), np.unique(a.month), np.random.default_rng(0)
    out = []
    for _ in range(repeats):
        half = np.isin(a.month, rng.permutation(months)[:len(months) // 2])
        out.append(daily_match(x, SPLITS[name](x[half], k), SPLITS[name](x[~half], k)))
    return np.median(out, axis=0)


def group_repeats(shapes, k, repeats=20):
    """Do k-means groups come back in random halves, against the same test on a smooth cloud with the same spread?"""
    import warnings

    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    warnings.filterwarnings('ignore')
    u = unit(shapes) - unit(shapes).mean(0)
    left, size, _ = np.linalg.svd(u, full_matrices=False)
    q, rng = (left * size)[:, :8], np.random.default_rng(0)
    real, cloud = [], []
    for _ in range(repeats):
        halves = [rng.choice(len(q), len(q) // 2, replace=False) for _ in 'ab']
        smooth = rng.normal(0, q.std(0), q.shape)
        for data, scores in ((q, real), (smooth, cloud)):
            one, two = (KMeans(k, n_init=5, random_state=0).fit(data[h]).predict(data) for h in halves)
            scores.append(adjusted_rand_score(one, two))
    return np.mean(real), np.mean(cloud)
