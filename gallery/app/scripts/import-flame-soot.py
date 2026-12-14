"""Freeze the 12 UBC calibration pairs and Figure 3B fit for the HIPS walkthrough.

Input is the unmodified XLSX or the ZIP from https://data.mendeley.com/datasets/8krwmzjjrp/1
(Matthew Jeronimo, 2019, CC BY 4.0). Run with Python, numpy, openpyxl and scipy:
    python scripts/import-flame-soot.py path/to/download.zip
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import least_squares

SHA256 = '7717733b4e9e136262f94b7946174ad5fb37463113eb3af2e28f66e002f9efa4'


def read_pairs(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        with zipfile.ZipFile(io.BytesIO(raw)) as package:
            name, = [n for n in package.namelist() if n.endswith('.xlsx')]
            raw = package.read(name)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('File does not match the v1 Mendeley checksum')
    sheet = load_workbook(io.BytesIO(raw), read_only=True, data_only=True).active
    rows = iter(sheet.values)
    header = next(rows)
    assert 'Sphere System Absorbance' in header[5] and 'ug cm-2' in header[6]
    pairs = sorted([dict(id=r[0], ec=r[6], tau=r[5]) for r in rows
                    if r[5] is not None and r[6] is not None], key=lambda r: r['ec'])
    assert len(pairs) == len({r['id'] for r in pairs}) == 12
    assert all(r['ec'] > 0 and r['tau'] > 0 for r in pairs)
    return pairs


def fit(pairs):
    x, y = np.array([[r['ec'], r['tau']] for r in pairs]).T
    # Relative error, as in the archived analysis. No rounding of the source cells.
    def residual(theta):
        a, p = theta
        return np.log(a*x / (1+a*x/p)) - np.log(y)
    result = least_squares(residual, [.12, 3], bounds=([0, .3], [1, 1e5]), gtol=1e-13, ftol=1e-13)
    assert result.success
    a, p = result.x
    def slope(i):
        return np.polyfit(np.log(x[i]), np.log(y[i]), 1)[0]
    draws = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
    slopes = [slope(i) for i in draws if np.unique(i).size > 1]
    lo, hi = np.quantile(slopes, [.025, .975])
    return dict(a=a, p=p, slope=slope(slice(None)), replicates=len(slopes), lo95=lo, hi95=hi)


if __name__ == '__main__':
    pairs = read_pairs(Path(sys.argv[1]))
    data = dict(doi='10.17632/8krwmzjjrp.1', sha256=SHA256, pairs=pairs, fit=fit(pairs))
    out = Path(__file__).resolve().parents[1] / 'src/lib/flameSoot.json'
    out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(data['fit'])
