"""Pack private prepared spectra for local scoring in the gallery. Optional private study attachments carry audited results."""
import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np

from . import published
from .io import sha256


def _model(folder):
    meta = json.loads((folder / 'model.json').read_text())
    file = folder / 'model.npz'
    if (meta.get('schema') != published.SCHEMA or meta['model_sha256'] != sha256(file)
            or tuple(meta['factors']) != published.FACTORS):
        raise ValueError('Expected an intact published five-factor model')
    with np.load(file, allow_pickle=False) as z:
        return dict(z), dict(blanks=meta['field_blanks'], limit=float(z['residual_limit']))


def pack(prepared, model, alternative, output, *, pretoria=False, site_model=None, network_model=None,
         temporal=(), replay=None):
    """Each row carries the part of the model grid its instrument actually covers."""
    ref, info = _model(model)
    alt, other = _model(alternative)
    for key in ('profiles', 'wavenumbers', 'mass_coefficients'):
        if not np.array_equal(ref[key], alt[key]):
            raise ValueError(f'Both weightings must use identical {key}')
    grid = ref['wavenumbers']
    if np.any(np.diff(grid) <= 0):
        raise ValueError('Model grid must be increasing')
    samples, blocks, seen = [], [grid, ref['profiles'], ref['weights'], alt['weights']], set()
    local = {}
    for folder in prepared:
        receipt = json.loads((folder / 'preparation.json').read_text())
        for name in ('inventory.csv', 'processed_scans.npz'):
            if receipt['files'][name] != sha256(folder / name):
                raise ValueError(f'Preparation checksum failed for {name}')
        spectra, w, rows = published._prepared(folder)
        covered = (grid >= w[0]) & (grid <= w[-1])
        if covered.mean() < .99:
            raise ValueError('Insufficient coverage for fixed-profile projection')
        if pretoria and receipt['protocol']['site'] == 'ZAPR':
            # Match the exploratory Pretoria check's pool in processed scan order.
            # Only channel SEs and blank IDs are needed to fit a new model in the browser.
            blanks = [fid for fid in spectra if rows[fid]['status'] == 'blank'][-13:]
            if len(blanks) != 13 or 'pretoria' in local:
                raise ValueError('Expected one Pretoria batch with at least 13 field blanks')
            traces = np.stack([np.interp(grid[covered], w, spectra[b]) for b in blanks])
            se = traces.std(axis=0, ddof=1) / np.sqrt(len(blanks))
            if not np.all(np.isfinite(se) & (se > 0)):
                raise ValueError('Invalid Pretoria blank standard errors')
            local['pretoria'] = dict(blanks=blanks, start=int(covered.argmax()), se=se.tolist())
        for fid, row in rows.items():
            if row['status'] != 'eligible':
                continue
            physical = fid.rsplit('-', 1)[0] if fid.count('-') == 2 else fid
            if physical in seen:
                raise ValueError(f'Multiple eligible spectra for physical filter {physical}')
            seen.add(physical)
            samples.append(dict(id=fid, date=row['date'], volume=float(row['volume_m3']),
                                ref=row['historical_102'].lower() == 'true',
                                start=int(covered.argmax()), n=int(covered.sum())))
            blocks.append(np.interp(grid[covered], w, spectra[fid]))
    if not samples or not all(np.isfinite(a).all() for a in blocks):
        raise ValueError('Expected finite model arrays and eligible spectra')
    if pretoria and not local:
        raise ValueError('Include the prepared Pretoria batch')
    if site_model:
        text = site_model.read_text(encoding='utf-8')
        if len(text) > 4 * 1024 * 1024 or json.loads(text).get('schema') != 'aeth-site-pmf/1':
            raise ValueError('Expected a private gallery site model')
        local['siteModel'] = text
    if network_model:
        text = network_model.read_text(encoding='utf-8')
        if len(text) > 12 * 1024 * 1024 or json.loads(text).get('schema') != 'aeth-network-pmf/1':
            raise ValueError('Expected a private gallery network model')
        local['networkModel'] = text
    if temporal:
        local['temporal'] = []
        for path in temporal:
            text = path.read_text(encoding='utf-8')
            if json.loads(text).get('schema') != 'aeth-temporal/1':
                raise ValueError('Expected a private temporal summary')
            local['temporal'].append(text)
    if replay:
        text = replay.read_text(encoding='utf-8')
        if json.loads(text).get('schema') != 'aeth-addis-replay/1':
            raise ValueError('Expected a private Addis replay')
        local['replay'] = text
    header = json.dumps(dict(**local, schema='aeth-fixed-pmf/1', channels=len(grid), samples=samples,
                             weights=[info, other], k=ref['mass_coefficients'].tolist()),
                        allow_nan=False, separators=(',', ':')).encode()
    if len(header) > 16 * 1024 * 1024:
        raise ValueError('PMF header exceeds 16 MiB')
    # Header byte count, JSON padded to 8 bytes, then little-endian float64 arrays.
    with os.fdopen(os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as stream:
        stream.write(struct.pack('<I', len(header)))
        stream.write(header)
        stream.write(b' ' * (-(4 + len(header)) % 8))
        for block in blocks:
            stream.write(np.ascontiguousarray(block, dtype='<f8').tobytes())
    return len(samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, nargs='+', required=True)
    for option in ('model', 'alternative', 'output'):
        p.add_argument('--' + option, type=Path, required=True)
    p.add_argument('--pretoria', action='store_true', help='Include the exploratory 13-blank Pretoria error model')
    p.add_argument('--site-model', type=Path, help='Carry a saved private model for optional comparison')
    p.add_argument('--network-model', type=Path, help='Carry a private temporal transfer model')
    p.add_argument('--temporal', type=Path, action='append', help='Carry a private temporal summary, repeat per window size')
    p.add_argument('--replay', type=Path, help='Carry the audited 2023 search replay')
    a = p.parse_args()
    if Path(__file__).resolve().parents[2] in a.output.resolve().parents:
        p.error('Choose a private destination outside the repository')
    count = pack(a.prepared, a.model, a.alternative, a.output, pretoria=a.pretoria,
                 site_model=a.site_model, network_model=a.network_model,
                 temporal=a.temporal, replay=a.replay)
    print(f'Packed {count} eligible filters')


if __name__ == '__main__':
    main()
