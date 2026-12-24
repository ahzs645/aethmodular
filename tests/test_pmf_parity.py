"""One synthetic problem that ties the Python and the gallery solvers together.

tests/fixtures/pmf_parity.json holds the problem and the Python answers. This file checks that Python still gives them,
gallery/app/src/lib/pmfParity.test.mjs that the browser code does. After an intended change of a solver, rebuild it with

    python -m tests.test_pmf_parity
"""
import json
from pathlib import Path

import numpy as np
import pytest

from src.pmf.published import nnls_rows
from src.pmf.solver import fit, objective_from_residual
from src.pmf.study import fit_shapes

FIXTURE = Path(__file__).parent / 'fixtures/pmf_parity.json'
SEEDS = (1, 10, 100)


def problem():
    """Three factors, 14 filters, 24 channels: signed noise, uneven errors, two outliers and one empty filter."""
    rng = np.random.default_rng(2026)
    j = np.arange(24)
    H = np.stack([np.exp(-((j - c) / s) ** 2) for c, s in ((4, 2.), (12, 3.), (19, 2.5))]) + .02
    G = rng.gamma(1.2, 1, (14, 3))
    G[:3] = np.eye(3) * 2
    se = np.linspace(.01, .03, 24)
    X = G @ H + rng.normal(0, 1, (14, 24)) * se
    X[5, 7] += .6
    X[9, 20] -= .5
    zero = -np.abs(rng.normal(0, 1, 24)) * se          # nothing positive to fit: every amplitude is zero
    return np.round(X, 6), np.round(se, 6), np.round(H, 6), np.round(zero, 6)


def answers():
    X, se, H, zero = problem()
    Y = np.vstack([X, zero])
    objective = {}
    for loss in ('quadratic', 'huber'):
        runs = [fit(X, np.tile(se, (len(X), 1)), 3, seed, loss=loss, delta=4., max_iter=20000, tol=1e-10) for seed in SEEDS]
        assert all(r['metrics']['converged'] for r in runs)
        objective[loss] = min(r['metrics']['objective'] for r in runs)
    profiles, trial = fit_shapes(X, se, 3, 1)
    return {'x': X.tolist(), 'se': se.tolist(), 'h': H.tolist(), 'zero': zero.tolist(),
            'nnls': nnls_rows((H / se).T, Y / se).tolist(), 'objective': objective,
            'shapes': {'profiles': profiles.tolist(), 'trial': trial}}


def test_fixture_is_what_python_gives():
    saved, now = json.loads(FIXTURE.read_text()), answers()
    assert saved.keys() == now.keys()
    for key in ('x', 'se', 'h', 'zero'):
        assert saved[key] == now[key]
    np.testing.assert_allclose(now['nnls'], saved['nnls'], rtol=1e-9, atol=1e-12)
    assert np.count_nonzero(saved['nnls'][-1]) == 0 and np.count_nonzero(np.array(saved['nnls'][:-1]) == 0) > 0
    for loss, value in saved['objective'].items():
        assert now['objective'][loss] == pytest.approx(value, rel=1e-7)
    np.testing.assert_allclose(now['shapes']['profiles'], saved['shapes']['profiles'], rtol=1e-8, atol=1e-10)
    assert {k: now['shapes']['trial'][k] for k in ('seed', 'steps', 'plateau')} == {
        k: saved['shapes']['trial'][k] for k in ('seed', 'steps', 'plateau')}


def test_window_fit_reaches_the_solver_objective():
    X, se, *_ = problem()
    reference = json.loads(FIXTURE.read_text())['objective']['quadratic']
    fits = [fit_shapes(X, se, 3, seed) for seed in SEEDS]
    assert all(t['plateau'] for _, t in fits)
    H, trial = min(fits, key=lambda f: f[1]['objective'])
    assert trial['objective'] == pytest.approx(reference, rel=1e-6)
    # The recorded objective is the loss of the saved profiles with the best amplitudes, or just above it.
    G = nnls_rows((H / se).T, X / se)
    assert objective_from_residual((X - G @ H) / se) == pytest.approx(trial['objective'], rel=1e-6)


if __name__ == '__main__':
    FIXTURE.write_text(json.dumps(answers(), separators=(',', ':')) + '\n')
    print(FIXTURE, FIXTURE.stat().st_size, 'bytes')
