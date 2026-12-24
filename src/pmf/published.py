"""Score filters with the published five-factor Addis Ababa FTIR PMF (the default PMF here).

The published solution (102 ETAD filters, 2023) is kept fixed. Its factor spectra
are recovered by non-negative least squares from the archived contributions
(``GF1..GF5``) and the same filters' baseline-corrected spectra; the archived
``K_F1..K_F5`` columns give one organic-mass coefficient per factor. New filters are
then expressed as non-negative amounts of those fixed factors. Nothing is refitted:
independent fits stay available through ``aeth pmf fit`` as an explicit option.

A model file holds spectra derived from laboratory data, so keep it with the
private runs and out of the public repository.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from .io import fresh_directory, read_records, sha256, write_json, write_table
from .solver import profile_match

SCHEMA = 'aethmodular-pmf-published/1'
FACTORS = ('Sea Salt Mixed', 'Wood Burning', 'Charcoal', 'Polluted Marine', 'Fossil Fuel')
KEYS = ('sea_salt_mixed', 'wood_burning', 'charcoal', 'polluted_marine', 'fossil_fuel')
WINDOWS = ((2500.0, 4000.0), (1520.0, 2300.0))
GF = tuple(f'GF{i}' for i in range(1, 6))
KF = tuple(f'K_F{i}(ug/m3)' for i in range(1, 6))
# The scan archived for ETAD-0037-5 is flat, unlike the one behind the published run.
EXCLUDE_FROM_RECOVERY = ('ETAD-0037-5',)
# The paper uses 12 field blanks without naming them; these are the 12 that
# start with the 2023 samples. They only weight the wavenumbers when scoring.
ASSUMED_BLANKS = tuple(f'ETAD-{i:04d}-7' for i in range(39, 128, 8))
# What prepare_native writes when the only thing wrong is the lot's field blanks. A refit needs those
# blanks for its uncertainties. A fixed library brings its own weights, so it can still score the filter.
HELD_FOR_BLANKS = 'insufficient blanks or nonpositive/nonfinite blank SD'


def load_spectra(path):
    """One prepared site: filter IDs, ascending wavenumbers and baseline-corrected spectra."""
    with np.load(Path(path) / 'processed_scans.npz', allow_pickle=False) as z:
        ids, w, y = z['sample_ids'].astype(str), z['wavenumbers'].astype(float), z['corrected'].astype(float)
    order = np.argsort(w)
    return ids, w[order], y[:, order]


def in_windows(w):
    """The published wavenumber windows: 4000-2500 and 2300-1520 cm-1."""
    return np.any([(w >= lo) & (w <= hi) for lo, hi in WINDOWS], axis=0)


def _prepared(path):
    ids, w, y = load_spectra(path)
    rows = {r['filter_id']: r for r in read_records(Path(path) / 'inventory.csv', ('filter_id', 'status'), unique='filter_id')}
    return dict(zip(ids, y)), w, rows


def nnls_rows(A, Y):
    """Non-negative least squares for every row of Y."""
    return np.stack([nnls(A, y)[0] for y in Y])


def calibrate(G, om, volume=None, use=slice(None)):
    """Turn factor amounts into mass: one non-negative coefficient per factor, so that the factors
    add up to the organic matter `om` (ug/m3) times the sampled volume of the filters in `use`.

    Returns the mass concentration of every filter and the coefficients. Without volumes both
    sides are taken as concentrations.
    """
    G, om = np.asarray(G), np.asarray(om)
    target = om if volume is None else om * volume
    k = nnls(G[use], target[use])[0]
    return (G * k if volume is None else G * k / np.asarray(volume)[:, None]), k


def match_and_calibrate(reference, G, H, om, volume, use=slice(None)):
    """Put a refit's factors in the order of the reference spectra, then calibrate them to mass.

    Returns G and H in the reference order, the cosine of each pair of spectra and the mass concentrations.
    """
    _, column, cosine, _ = profile_match(reference, H)
    G, H = G[:, column], H[column]
    return G, H, cosine, calibrate(G, om, volume, use)[0]


def _relative_residual(X, fit):
    size = np.linalg.norm(X, axis=1)
    return np.divide(np.linalg.norm(X - fit, axis=1), size, out=np.full(len(X), np.nan), where=size > 0)


def build_model(prepared, contributions, output, *, blanks=ASSUMED_BLANKS, exclude=EXCLUDE_FROM_RECOVERY):
    """Recover the published factor spectra and mass coefficients from local data."""
    spectra, w, rows = _prepared(prepared)
    archive = {}
    for r in read_records(contributions, ('oldDate', *GF, *KF)):
        from .intake import parse_date
        date = str(parse_date(r['oldDate']))[:10]
        if date in archive:
            raise ValueError(f'Archived contributions repeat the date {date}')
        archive[date] = r
    by_date = {}
    for fid, r in rows.items():
        if fid in spectra and r['status'] in ('eligible', 'held') and r.get('date') and r.get('volume_m3'):
            by_date.setdefault(str(r['date'])[:10], []).append(fid)
    unmatched = [d for d in archive if len(by_date.get(d, [])) != 1]
    if unmatched:
        raise ValueError(f'{len(unmatched)} archived dates lack exactly one prepared filter, first {unmatched[0]}')
    dates = [d for d in archive if by_date[d][0] not in exclude]
    ids = [by_date[d][0] for d in dates]
    missing = [b for b in blanks if b not in spectra]
    if missing or len(blanks) < 2:
        raise ValueError(f'Field blanks unavailable: {missing or "fewer than two given"}')
    keep = in_windows(w)
    X = np.stack([spectra[i] for i in ids])[:, keep]
    G = np.array([[float(archive[d][c]) for c in GF] for d in dates])
    K = np.array([[float(archive[d][c]) for c in KF] for d in dates])
    V = np.array([float(rows[i]['volume_m3']) for i in ids])
    H = nnls_rows(G, X.T).T
    ratio = np.divide(K * V[:, None], G, out=np.full(G.shape, np.nan), where=G > 0)
    k = np.nanmedian(ratio, axis=0)
    spread = np.nanmax(np.abs(ratio / k - 1), axis=0)
    if not np.isfinite(k).all() or np.any(spread > .05):
        raise ValueError('Archived K_F columns are not one constant per factor times GF / volume')
    blank = np.stack([spectra[b] for b in blanks])[:, keep]
    se = blank.std(axis=0, ddof=1) / np.sqrt(len(blanks))
    if np.any(se <= 0):
        raise ValueError('Field blanks have no variability at some wavenumbers')
    A = (H / se).T
    scored = nnls_rows(A, X / se)
    rel = _relative_residual(X, scored @ H)
    limit = float(np.quantile(rel, .95))
    mass = scored * k / V[:, None]
    out = fresh_directory(output)
    np.savez_compressed(out / 'model.npz', profiles=H, wavenumbers=w[keep], weights=se, mass_coefficients=k,
                        residual_limit=limit)
    info = {'schema': SCHEMA, 'status': 'passed', 'operation': 'published-build', 'factors': list(FACTORS),
            'training_filters': len(ids), 'wavenumbers': int(keep.sum()), 'excluded_from_recovery': sorted(exclude),
            'field_blanks': list(blanks), 'field_blanks_confirmed_by_authors': False,
            'mass_coefficient_ug_per_unit': k.tolist(), 'residual_limit': limit,
            'reproduction': {'r_by_factor': [float(np.corrcoef(mass[:, i], K[:, i])[0, 1]) for i in range(5)],
                             'share_archived': (K.sum(0) / K.sum()).tolist(), 'share_scored': (mass.sum(0) / mass.sum()).tolist(),
                             'same_dominant_factor': float((mass.argmax(1) == K.argmax(1)).mean())},
            'inputs': {'contributions': sha256(contributions), 'processed_scans': sha256(Path(prepared) / 'processed_scans.npz')},
            'model_sha256': sha256(out / 'model.npz')}
    write_json(out / 'model.json', info)
    return info


def read_model(folder):
    """The record and arrays of an intact published model directory."""
    folder = Path(folder)
    info = json.loads((folder / 'model.json').read_text(encoding='utf-8'))
    if info.get('schema') != SCHEMA or info['model_sha256'] != sha256(folder / 'model.npz'):
        raise ValueError('Not an intact published PMF model directory')
    with np.load(folder / 'model.npz', allow_pickle=False) as z:
        return info, dict(z)


def score(prepared, model, output, *, home_site='ETAD', score_held_for_blanks=False):
    """Score every eligible prepared filter with a fixed published model.

    `score_held_for_blanks` adds the filters held only because their lot has too few usable field
    blanks, and marks them in an extra column. The default output is unchanged.
    """
    info, z = read_model(model)
    H, grid, se, k, limit = (z[n] for n in ('profiles', 'wavenumbers', 'weights', 'mass_coefficients', 'residual_limit'))
    spectra, w, rows = _prepared(prepared)
    # Instruments store slightly different grids. Interpolate, never extrapolate.
    covered = (grid >= w[0]) & (grid <= w[-1])
    if covered.mean() < .99:
        raise ValueError('Prepared spectra do not cover the published wavenumber windows')
    def held_for_blanks(r):
        return r['status'] == 'held' and r.get('reason') == HELD_FOR_BLANKS

    ids = [i for i, r in rows.items() if i in spectra and (
        r['status'] == 'eligible' or (score_held_for_blanks and held_for_blanks(r)))]
    if not ids:
        raise ValueError('No eligible filters to score')
    H, se, grid = H[:, covered], se[covered], grid[covered]
    X = np.stack([np.interp(grid, w, spectra[i]) for i in ids])
    G = nnls_rows((H / se).T, X / se)
    rel = _relative_residual(X, G @ H)
    records = []
    for i, fid in enumerate(ids):
        r = rows[fid]
        mass = G[i] * k / float(r['volume_m3'])
        total = mass.sum()
        fits = bool(np.isfinite(rel[i]) and rel[i] <= limit)
        site = r.get('site') or fid.split('-')[0]
        records.append({'site': site, 'filter_id': fid, 'date': r.get('date', ''), 'lot': r.get('lot', ''),
                        **{f'{n}_ug_m3': float(v) for n, v in zip(KEYS, mass)}, 'pmf_om_ug_m3': float(total),
                        **{f'{n}_share': float(v / total) if total > 0 else '' for n, v in zip(KEYS, mass)},
                        'dominant': FACTORS[int(mass.argmax())] if total > 0 else '',
                        'relative_residual': float(rel[i]) if np.isfinite(rel[i]) else '',
                        'fits_published_factors': fits, 'home_site': site == home_site,
                        **({'too_few_lot_blanks': held_for_blanks(r)} if score_held_for_blanks else {})})
    good = sum(r['fits_published_factors'] for r in records)
    sites = sorted({r['site'] for r in records})
    out = fresh_directory(output)
    write_table(out / 'contributions.csv', records)
    # Low residuals say the factors reconstruct a spectrum, not that the sources are the same elsewhere.
    review = sites != [home_site] or good / len(records) < .8
    result = {'schema': SCHEMA, 'status': 'review_required' if review else 'passed', 'operation': 'published-score',
              'sites': sites, 'filters': len(records), 'fits_published_factors': good, 'residual_limit': float(limit),
              'model_sha256': info['model_sha256'], 'contributions': sha256(out / 'contributions.csv'),
              'notes': 'Shares are of organic matter, not PM2.5. Factor names were assigned for Addis Ababa; '
                       'at other sites they are spectral similarities, not identified sources.'}
    if score_held_for_blanks:
        result['too_few_lot_blanks'] = sum(r['too_few_lot_blanks'] for r in records)
    write_json(out / 'manifest.json', result)
    return result
