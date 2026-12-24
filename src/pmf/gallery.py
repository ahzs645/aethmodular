"""Pack private prepared spectra for local scoring in the gallery. No fitted scores are exported."""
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


def pack(prepared, model, alternative, output):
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
    for folder in prepared:
        receipt = json.loads((folder / 'preparation.json').read_text())
        for name in ('inventory.csv', 'processed_scans.npz'):
            if receipt['files'][name] != sha256(folder / name):
                raise ValueError(f'Preparation checksum failed for {name}')
        spectra, w, rows = published._prepared(folder)
        covered = (grid >= w[0]) & (grid <= w[-1])
        if covered.mean() < .99:
            raise ValueError('Insufficient coverage for fixed-profile projection')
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
    header = json.dumps(dict(schema='aeth-fixed-pmf/1', channels=len(grid), samples=samples,
                             weights=[info, other], k=ref['mass_coefficients'].tolist()),
                        allow_nan=False, separators=(',', ':')).encode()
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
    a = p.parse_args()
    if Path(__file__).resolve().parents[2] in a.output.resolve().parents:
        p.error('Choose a private destination outside the repository')
    print(f'Packed {pack(a.prepared, a.model, a.alternative, a.output)} eligible filters')


if __name__ == '__main__':
    main()
