"""Index SPARTAN scans and export exact, on-demand inputs for the VIBES solver comparison.

Both archived pyvibes runs used the same 87-blank background. Keep their
original float32 channels, including the raw inputs for failed reference fits.
The browser fits Newton on this same background, even for filters for which the
production gallery later adopted a different, lot-specific model.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'research/ftir_hips_chem/scripts'))
import vibes_batch as vb  # noqa: E402

TABLES = ROOT / 'research/ftir_hips_chem/output/tables'
RUNS = (TABLES / 'network_baselines_20261019', TABLES / 'network_baselines_20261203')
REFIT = TABLES / 'network_baselines_v2_20261103/vibes_fit_diagnostics.csv'
CALIBRATION = TABLES / 'vibes_fullrange/interpretation_20261002/benchmark/pls_full_pool_uncapped_full.npz'
DATA = ROOT / 'gallery/app/public/data'
OUT = DATA / 'experimental/vibes_comparison.json'
BLOCK_SIZE = 16


def background(bundle: Path):
    with np.load(bundle / 'background_model.npz') as bg:
        n, rank = bg['components'].shape
        if rank != 70 or len(bg['blank_ids']) != 87:
            raise ValueError('Expected the network background with 87 blanks and rank 70')
        digest = hashlib.sha256(bg['mean'].astype('<f8').tobytes() + bg['components'].astype('<f8').tobytes()).hexdigest()
        return digest, dict(first=float(bg['wn'][0]), last=float(bg['wn'][-1]), n=n), rank


def comparison() -> dict:
    network = json.loads((DATA / 'spartan_network/index.json').read_text())
    sites = {s['code']: s['name'] for s in network['sites'] if s['n_ftir_analyses']}
    refit = pd.read_csv(REFIT).set_index('analysis_id', verify_integrity=True)
    digest, grid, rank = background(RUNS[0] / 'vibes_bundle')
    n = grid['n']
    with np.load(CALIBRATION) as model:
        mean = model['x_mean'].ravel()
        coefficient = model['coefficient'].ravel()
        intercept = float(model['intercept'].item())
        components = int(model['components'].item())
    if mean.size != n or coefficient.size != n or components != 4:
        raise ValueError('Expected the four-component calibration on the network grid')

    records = []
    missing_refits = []
    for folder in RUNS:
        bundle = folder / 'vibes_bundle'
        if background(bundle) != (digest, grid, rank):
            raise ValueError('Mismatched VIBES background or grid')
        cases = pd.read_csv(bundle / 'cases.csv').fillna({'date': ''})
        saved = pd.read_csv(folder / 'vibes_fit_diagnostics.csv').set_index('case_row', verify_integrity=True)
        raw = np.load(bundle / 'X_model_grid.npy', mmap_mode='r')
        baseline = np.load(folder / 'vibes_baselines_model_grid.npy', mmap_mode='r')
        if raw.shape != baseline.shape or raw.shape != (len(cases), n) or raw.dtype != '<f4' or baseline.dtype != '<f4':
            raise ValueError('Expected matching float32 spectra on the model grid')
        for case in cases.itertuples(index=False):
            i, aid = case.case_row, case.analysis_id
            old = saved.loc[i]
            if (old.sample_id != f'network:{aid}' or old.loss != 'PB' or old.components != rank
                    or old.tau != 0.1 or not np.isfinite(raw[i]).all()):
                raise ValueError(f'Incompatible fit for analysis {aid}')
            ec = None
            if old.success:
                if not (old.sigma > 0 and 'RELATIVE REDUCTION' in old.message and np.isfinite(baseline[i]).all()):
                    raise ValueError(f'Incomplete reference for analysis {aid}')
                ec = float((raw[i].astype(float) - baseline[i] - mean) @ coefficient + intercept)
            # The adoption study's screening rule applies to the original fit.
            flagged = bool(old.success and old.iterations < 30)
            refit_ec = None
            lot_specific = False
            if folder == RUNS[0]:
                new = refit.loc[aid]
                if (new.case_row != i or new.filter_id != case.filter_id or not new.success or not new.map_certified
                        or new.premature_stop != flagged or old.success != new.saved_success):
                    raise ValueError(f'Adoption study mismatch for analysis {aid}')
                if ec is not None and not np.isclose(ec, new.ec_saved_baseline_frozen_model_ug, atol=1e-8, rtol=0):
                    raise ValueError(f'EC calibration mismatch for analysis {aid}')
                # The 76 lot-specific refits answer a different question.
                lot_specific = new.vibes_model != 'b87'
                if not lot_specific:
                    refit_ec = float(new.ec_newton_baseline_frozen_model_ug)
            scan = dict(key=case.filter_key, filter=case.filter_id, analysis=aid, site=case.code,
                        type=case.filter_type, date=case.date, qc=int(case.qc), flagged=flagged, lotSpecific=lot_specific,
                        iterations=int(old.iterations), sigma=float(old.sigma) if old.success else None,
                        elbo=float(old.elbo) if old.success else None, referenceEC=ec, refitEC=refit_ec)
            if case.filter_type == 'PM2.5' and refit_ec is None:
                missing_refits.append((scan, raw[i].astype(float)))
            # Each record identifies itself, so an index and a stale block cannot silently swap scans.
            record = struct.pack('<I', aid) + raw[i].tobytes() + (baseline[i].tobytes() if old.success else b'')
            records.append((scan, record))

    # Rank the whole library on one background. The later supplement and the
    # lot-specific cases have no archived Newton prediction on this background.
    if missing_refits:
        with np.load(RUNS[0] / 'vibes_bundle/background_model.npz') as bg:
            mu, basis = bg['mean'].astype(float), bg['components'].astype(float)
        spectra = np.stack([x for _, x in missing_refits])
        noise = vb.fit_elbo_newton(spectra, mu, basis, tau=0.1)
        if not noise.success.all():
            raise ValueError('Noise fit failed while completing the comparison library')
        fit = vb.solve_map_batch(spectra, mu, basis, sigma=noise.sigma, tau=0.1)
        if not fit.converged.all():
            raise ValueError('Uncertified baseline while completing the comparison library')
        predictions = (spectra - fit.baseline - mean) @ coefficient + intercept
        for (scan, _), ec in zip(missing_refits, predictions, strict=True):
            scan['refitEC'] = float(ec)

    if len({s['analysis'] for s, _ in records}) != len(records):
        raise ValueError('Duplicate analysis across network archives')
    counts = Counter(s['site'] for s, _ in records)
    if counts != Counter({s['code']: s['n_ftir_analyses'] for s in network['sites']}):
        raise ValueError('The comparison and SPARTAN archive have different site coverage')
    if not {('ETAD-0053', 686), ('ETAD-0001', 3200)} <= {(s['key'], s['analysis']) for s, _ in records}:
        raise ValueError('Missing the paired examples')

    # Keep the initial examples together. The index contains no spectral arrays.
    records.sort(key=lambda r: (not (r[0]['site'] == 'ETAD' and r[0]['type'] == 'PM2.5'
                                    and (r[0]['flagged'] or r[0]['analysis'] == 3200)),
                                r[0]['key'], r[0]['analysis']))
    directory = OUT.with_suffix('')
    directory.mkdir(parents=True, exist_ok=True)
    blocks = []
    for pos in range(0, len(records), BLOCK_SIZE):
        buf = bytearray()
        for scan, record in records[pos:pos + BLOCK_SIZE]:
            scan.update(block=len(blocks), offset=len(buf))
            buf.extend(record)
        path = directory / (hashlib.sha256(buf).hexdigest()[:20] + '.bin.gz')
        path.write_bytes(gzip.compress(buf, compresslevel=4, mtime=0))
        blocks.append(path.relative_to(DATA).as_posix())
    return dict(schema_version=2, background_sha256=digest, grid=grid, rank=rank, tau=0.1, sites=sites,
                blocks=blocks, scans=[s for s, _ in records],
                calibration=dict(components=components, mean=mean.tolist(), coefficient=coefficient.tolist(), intercept=intercept))


if __name__ == '__main__':
    payload = comparison()
    OUT.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n')
    print(f"  {OUT.relative_to(ROOT)} ({len(payload['scans'])} scans in {len(payload['blocks'])} blocks)")
