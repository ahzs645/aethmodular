"""Rebuild the repeated time windows and the combined gallery study of a batch: `aeth pmf study`.

The gallery's own code makes the calendars and the scores (workflows/pmf_exploratory/window_study.mjs), this module
fits the shapes, and gallery/app/scripts/bundle-pmf-windows.mjs puts the fitted spectra in the file and checks every
score again. Fits are saved one by one, so the same command goes on after an interruption, and a later batch can
start from the fits of an earlier one (--reuse). Everything is private: keep it outside the repository.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time

import numpy as np

from .io import canonical_hash, private_destination, sha256
from .solver import array_sha256

REPO = Path(__file__).resolve().parents[2]
APP = REPO / 'gallery/app'
WINDOWS = REPO / 'research/ftir_hips_chem/workflows/pmf_exploratory/window_study.mjs'
MONTHS = ('1', '3', '6', '12')
SEEDS = (1, 10, 100)


def _uniform(state, n):
    """The gallery's random numbers (sitePmf.ts): a 32-bit congruential generator, scaled to 0.2 to 1.8."""
    out = np.empty(n)
    for i in range(n):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = state / 4294967296 * 1.6 + .2
    return state, out


def fit_shapes(x, se, rank, seed, cap=6000):
    """The quadratic fit of `fitShapes` in gallery/app/src/lib/sitePmf.ts: same starts, updates and stopping rule.

    x: filters x channels, signed. Returns profiles that sum to one and the trial record of the gallery.
    """
    a = np.ascontiguousarray(np.asarray(x, dtype=float) / se)
    n, m = a.shape
    state, r = _uniform(seed, rank * m)
    h = r.reshape(rank, m) * np.maximum(a, 0).mean(0) / rank
    g = _uniform(state, rank * n)[1].reshape(rank, n)

    across, left = np.ascontiguousarray(a.T), np.empty_like(a)      # a contiguous transpose multiplies far faster

    def update(f, other, data):
        gram, rhs = other @ other.T, other @ data
        for k in range(rank):
            d = gram[k, k]
            f[k] = np.maximum(0., f[k] + (rhs[k] - gram[k] @ f) / d) if d > 0 else 0.

    last, stable, step = np.inf, 0, 0
    for step in range(0, cap + 1):
        if step % 10 == 0:
            np.subtract(a, np.matmul(np.ascontiguousarray(g.T), h, out=left), out=left)
            q = float(np.dot(left.ravel(), left.ravel()))
            if not np.isfinite(q) or q > last * (1 + 1e-9) + 1e-8:
                raise ValueError('Unstable fit. Try fewer factors.')
            stable = stable + 1 if np.isfinite(last) and last - q <= 1e-6 * max(1., last) else 0
            last = q
        if stable >= 3 or step == cap:
            break
        update(g, h, across)
        update(h, g, a)
    h = h * se
    total = h.sum(1, keepdims=True)
    if not np.all(total > 0):
        raise ValueError('A factor collapsed. Try fewer factors or a longer training period.')
    return h / total, {'seed': seed, 'objective': last, 'steps': step, 'plateau': stable >= 3}


def read_pack(path):
    """Spectra by physical filter, their place on the grid, and the reference errors of a gallery file."""
    from .batch import physical_id
    with Path(path).open('rb') as f:
        size = struct.unpack('<I', f.read(4))[0]
        header = json.loads(f.read(size))
        f.seek((4 + size + 7) // 8 * 8)
        m = header['channels']
        f.seek(6 * m * 8, os.SEEK_CUR)                   # grid and five profiles
        errors = np.fromfile(f, '<f8', 2 * m)[:m]
        spectra = {physical_id(s['id']): (s['start'], np.fromfile(f, '<f8', s['n'])) for s in header['samples']}
    return spectra, errors


def _fit_job(task):
    from threadpoolctl import threadpool_limits

    path, x, se, job, options = task
    trials, best, profiles, error = [], 0, None, None
    with threadpool_limits(limits=1):
        for seed in SEEDS[:options['starts']]:
            try:
                h, trial = fit_shapes(x, se, options['rank'], seed, options['cap'])
            except ValueError as exc:
                error = str(exc)
                break
            trials.append(trial)
            if len(trials) == 1 or trial['objective'] < trials[best]['objective']:
                best, profiles = len(trials) - 1, h
    library = {'error': error} if error else {'profiles': profiles.tolist(), 'trials': trials, 'best': best}
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'ids': job['ids'], 'data': job['data'], 'library': library}, separators=(',', ':')))
    temp.replace(path)


def _saved(path, job):
    """A saved fit counts only for the same filters with the same spectra, errors and settings."""
    if not path.is_file():
        return False
    try:
        f = json.loads(path.read_text())
    except ValueError:
        return False
    return f.get('ids') == job['ids'] and f.get('data') == job['data']


def fit_all(study, work, jobs=4, reuse=()):
    plan = json.loads((work / 'plan.json').read_text())
    spectra, errors = read_pack(study)
    lo, hi = plan['start'], plan['end']
    se = errors[lo:hi]
    options = {k: plan[k] for k in ('rank', 'cap', 'starts')}
    folder = work / 'fits'
    todo, copied = [], 0
    for job in sorted(plan['jobs'], key=lambda j: -len(j['ids'])):
        x = np.stack([spectra[i][1][lo - spectra[i][0]:hi - spectra[i][0]] for i in job['ids']])
        job['data'] = canonical_hash({'x': array_sha256(x), 'se': array_sha256(se), **options})
        path = folder / f"{job['key']}.json"
        if _saved(path, job):
            continue
        earlier = next((p for p in (Path(r) / 'fits' / path.name for r in reuse) if _saved(p, job)), None)
        if earlier:
            shutil.copyfile(earlier, path)
            copied += 1
        else:
            todo.append((path, x, se, job, options))
    if todo:
        with ProcessPoolExecutor(min(jobs, len(todo)), mp_context=get_context('spawn')) as pool:
            list(pool.map(_fit_job, todo))
    return {'training_sets': len(plan['jobs']), 'fitted': len(todo), 'reused': copied}


def _node(*command):
    node = shutil.which('node')
    if not node or not (APP / 'node_modules').is_dir():
        raise RuntimeError('This needs Node 22.18 or newer and the gallery dependencies (npm ci in gallery/app)')
    done = subprocess.run([node, *map(str, command)], cwd=APP, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f'{Path(command[0]).name} failed: {done.stderr.strip()[-600:]}')
    return done.stdout.strip()


def run_study(batch, model, alternative, output, *, first='2022-10', last='2026-09', months=MONTHS, site_model=None,
              replay=None, jobs=4, reuse=()):
    """From a batch output to one gallery file with the network model, the repeated windows and their fitted spectra."""
    from .gallery import PRETORIA_BLANKS, pack

    started = time.perf_counter()
    batch, model, alternative = (Path(p).expanduser() for p in (batch, model, alternative))
    output = private_destination(output)
    if not set(months) <= set(MONTHS):
        raise ValueError(f'Window lengths are {", ".join(MONTHS)} months')
    record = json.loads((batch / 'batch.json').read_text(encoding='utf-8'))
    sites = {s['site']: s for s in record['sites'] if s['status'] in ('passed', 'review_required') and int(s['eligible'])}
    if not sites:
        raise ValueError('The batch has no site with eligible filters')
    settings = {'batch_sha256': sha256(batch / 'batch.json'), 'model': sha256(model / 'model.npz'),
                'alternative': sha256(alternative / 'model.npz'), 'first': first, 'last': last, 'months': list(months)}
    study = output / 'PMF-study.pmf'
    if study.exists():
        raise FileExistsError(f'{study} exists; choose a new folder')
    if output.exists():
        receipt = output / 'settings.json'
        if not receipt.is_file() or json.loads(receipt.read_text()) != settings:
            raise ValueError('This folder was started with other inputs or settings. Choose a new one')
    else:
        output.mkdir(parents=True, mode=0o700)
        (output / 'fits').mkdir()
        (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    # Only the fits are kept between runs. The rest is made again in seconds.
    for old in (*output.glob('*.pmf'), *output.glob('temporal-*.json'), output / 'plan.json', output / 'network-model.json'):
        old.unlink(missing_ok=True)
    shutil.rmtree(output / 'profiles', ignore_errors=True)
    (output / 'profiles').mkdir()
    prepared = [batch / 'prep' / s for s in sorted(sites)]
    options = dict(pretoria=int(sites.get('ZAPR', {}).get('blank', 0)) >= PRETORIA_BLANKS)
    base, summaries = output / 'base.pmf', output / 'summaries.pmf'
    filters = pack(prepared, model, alternative, base, **options)
    print(_node(WINDOWS, 'plan', base, output, first, last, ','.join(months)), flush=True)
    result = fit_all(base, output, jobs, [Path(r).expanduser() for r in reuse])
    print(f'{result["fitted"]} training sets fitted, {result["reused"]} reused, {time.perf_counter() - started:.0f} s', flush=True)
    print(_node(WINDOWS, 'finish', base, output), flush=True)
    pack(prepared, model, alternative, summaries, **options, network_model=output / 'network-model.json',
         temporal=[output / f'temporal-{m}mo.json' for m in months],
         site_model=Path(site_model).expanduser() if site_model else None, replay=Path(replay).expanduser() if replay else None)
    print(_node(APP / 'scripts/bundle-pmf-windows.mjs', summaries, output / 'profiles', study), flush=True)
    base.unlink()
    summaries.unlink()
    return {'operation': 'study', 'status': 'passed', 'filters': filters, 'sites': len(sites), **result,
            'study_sha256': sha256(study), 'seconds': round(time.perf_counter() - started, 1)}
