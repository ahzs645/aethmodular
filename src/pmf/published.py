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

from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from .io import fresh_directory, read_records, sha256, write_json, write_table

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


def _prepared(path):
    path = Path(path)
    with np.load(path / 'processed_scans.npz', allow_pickle=False) as z:
        ids, w, y = z['sample_ids'].astype(str), z['wavenumbers'].astype(float), z['corrected'].astype(float)
    order = np.argsort(w)
    rows = {r['filter_id']: r for r in read_records(path / 'inventory.csv', ('filter_id', 'status'), unique='filter_id')}
    return dict(zip(ids, y[:, order])), w[order], rows


def _nnls_rows(A, Y):
    return np.stack([nnls(A, y)[0] for y in Y])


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
    keep = np.any([(w >= lo) & (w <= hi) for lo, hi in WINDOWS], axis=0)
    X = np.stack([spectra[i] for i in ids])[:, keep]
    G = np.array([[float(archive[d][c]) for c in GF] for d in dates])
    K = np.array([[float(archive[d][c]) for c in KF] for d in dates])
    V = np.array([float(rows[i]['volume_m3']) for i in ids])
    H = _nnls_rows(G, X.T).T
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
    scored = _nnls_rows(A, X / se)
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


def score(prepared, model, output, *, home_site='ETAD'):
    """Score every eligible prepared filter with a fixed published model."""
    model = Path(model)
    import json
    info = json.loads((model / 'model.json').read_text(encoding='utf-8'))
    if info.get('schema') != SCHEMA or info['model_sha256'] != sha256(model / 'model.npz'):
        raise ValueError('Not an intact published PMF model directory')
    with np.load(model / 'model.npz', allow_pickle=False) as z:
        H, grid, se, k, limit = (z[n] for n in ('profiles', 'wavenumbers', 'weights', 'mass_coefficients', 'residual_limit'))
    spectra, w, rows = _prepared(prepared)
    # Instruments store slightly different grids. Interpolate, never extrapolate.
    covered = (grid >= w[0]) & (grid <= w[-1])
    if covered.mean() < .99:
        raise ValueError('Prepared spectra do not cover the published wavenumber windows')
    ids = [i for i, r in rows.items() if r['status'] == 'eligible' and i in spectra]
    if not ids:
        raise ValueError('No eligible filters to score')
    H, se, grid = H[:, covered], se[covered], grid[covered]
    X = np.stack([np.interp(grid, w, spectra[i]) for i in ids])
    G = _nnls_rows((H / se).T, X / se)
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
                        'fits_published_factors': fits, 'home_site': site == home_site})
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
    write_json(out / 'manifest.json', result)
    return result
