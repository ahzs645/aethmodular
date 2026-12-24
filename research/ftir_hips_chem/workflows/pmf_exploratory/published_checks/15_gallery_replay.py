"""Recreate three full-grid winners from the local search audit for the private gallery.

Run with the repository environment after building pmf_rust. All outputs contain
derived laboratory data. Use a fresh path outside the repository.
"""
import argparse
from collections import Counter
import csv
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from pmf_rust import native  # noqa: E402

pmf = importlib.import_module('14_every_blank_set')


def build(search, audit, archive, inventory):
    data = pmf.Data(search, step=1)
    archived = json.loads(archive.read_text())
    names = [s['label'] for s in archived['sources']]
    with inventory.open() as fp:
        rows = list(csv.DictReader(fp))
    counts_by_status = Counter(row['status'] for row in rows)
    if ({row['site'] for row in rows} != {'ETAD'} or len({row['filter_id'] for row in rows}) != len(rows)
            or set(counts_by_status) != {'eligible', 'excluded', 'held', 'blank'}):
        raise ValueError('Expected the audited Addis preparation inventory')
    eligible = {row['filter_id'] for row in rows if row['status'] == 'eligible'}
    matched = [r for r in archived['rows'] if r['filter_id'] in eligible]
    missing = [r for r in rows if r['historical_102'].lower() == 'true' and r['status'] != 'eligible']
    if len(missing) != 1 or 'flat' not in missing[0]['reason'].lower() or len(archived['rows']) != 102:
        raise ValueError('Check the original archive and the documented flat scan')
    mass = np.asarray([[r['ugm3'][key] for key in names] for r in matched])
    # Exact K_F rows check the order independently of the lookup by physical ID.
    if len(matched) != 101 or not np.allclose(mass, data.K, rtol=0, atol=5.1e-7):
        raise ValueError('Gallery contribution table differs from the search calibration set')
    with (audit / 'confirmed_pairs.csv').open() as file:
        pairs = list(csv.DictReader(file))
    with (audit / 'confirmation_summary.csv').open() as file:
        counts = {r['method']: r for r in csv.DictReader(file)}
    if len(pairs) != int(counts['all']['confirmed_pairs']) or len({r['set'] for r in pairs}) != 3071:
        raise ValueError('Expected the complete confirmed-pair audit')
    lib = native.library()
    fits = []
    for method in ('robust_wide', 'standard', 'robust'):
        row = min((r for r in pairs if r['setting'] == method), key=lambda r: float(r['misfit']))
        index, seed, push = int(row['set']), int(row['seed']), float(row['push'])
        if row['blanks'] != data.name(index):
            raise ValueError('Blank combination differs from the search')
        error = data.error([index])
        g, h = pmf.start(data.X, error, seed)
        G, H, info = native.fit(lib, np.ascontiguousarray(data.X), error[0], g[0], h[0], pmf.LIMIT[method])
        order, cosine = native.align(data.F, H)
        turn = (0., *pmf.PUSH).index(push)
        x = G[turn][:, order[turn]]
        profiles = H[turn][:, order[turn]].T
        k = nnls(x, data.K.sum(axis=1) * data.V)[0]
        fitted = x * k / data.V[:, None]
        misfit = np.linalg.norm(fitted - data.K) / np.linalg.norm(data.K)
        if (not info[1] or int(info[0]) != int(row['full_winning_steps'])
                or abs(misfit - float(row['misfit'])) > 1e-7
                or abs(cosine[turn] - float(row['lowest_cosine'])) > 1e-7):
            raise ValueError('Replay differs from the full-grid checkpoint')
        print(method, index, 'misfit', misfit, 'dominant matches',
              (data.K.argmax(1) == fitted.argmax(1)).sum(), 'shares', fitted.sum(0) / fitted.sum())
        fits.append(dict(method=method, index=index, seed=seed, push=push, steps=int(info[0]),
                         misfit=misfit, cosine=float(cosine[turn]), blanks=data.ids[data.sets[index]].tolist(),
                         confirmed=int(counts[method]['confirmed_pairs']), candidates=int(counts[method]['candidate_pairs']),
                         k=k.tolist(), profiles=profiles.tolist(), joint=fitted.tolist()))
    return dict(schema='aeth-addis-replay/1', ids=[r['id'] for r in matched],
                inventory=dict(counts_by_status), archived=data.K.tolist(),
                volume=data.V.tolist(), fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('search', 'audit', 'archive', 'inventory', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if HERE.parents[4] in args.output.resolve().parents:
        parser.error('Keep the replay outside the repository')
    replay = build(args.search, args.audit, args.archive, args.inventory)
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as fp:
        json.dump(replay, fp, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
