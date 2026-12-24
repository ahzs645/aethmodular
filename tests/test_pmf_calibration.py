"""One loader, one least squares and one mass calibration for the published PMF and its check scripts.

The formulas below are the copies that the check scripts used to carry. The shared helpers must return the same bits.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment, nnls

from src.pmf.published import calibrate, in_windows, load_spectra, match_and_calibrate, nnls_rows
from src.pmf.solver import profile_match

CHECKS = Path(__file__).resolve().parents[1] / 'research/ftir_hips_chem/workflows/pmf_exploratory/published_checks'


def module(name):
    spec = importlib.util.spec_from_file_location('pmf_' + name[:2], CHECKS / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(params=range(5))
def case(request):
    rng = np.random.default_rng(request.param)
    F = rng.gamma(1, 1, (5, 60))
    order = rng.permutation(5)
    G = rng.gamma(1, .1, (40, 5))
    G[:, 2] *= rng.random() < .5          # sometimes a factor without any mass
    H = (F * rng.uniform(.8, 1.2, F.shape))[order]
    return SimpleNamespace(rng=rng, F=F, G=G, H=H, V=rng.uniform(5, 8, 40), OM=rng.gamma(2, 3, 40), ok=rng.random(40) < .8)


def test_matched_calibration_equals_the_copies(case):
    F, G0, H0, V, OM, ok = (getattr(case, k) for k in ('F', 'G', 'H', 'V', 'OM', 'ok'))
    _, column, cosine, _ = profile_match(F, H0)
    G = G0[:, column]
    got = match_and_calibrate(F, G0, H0, OM, V)
    for a, b in zip(got, (G, H0[column], cosine, G * nnls(G, OM * V)[0] / V[:, None])):     # scripts 05, 12, 13
        np.testing.assert_array_equal(a, b)
    subset = match_and_calibrate(F, G0, H0, OM, V, ok)[3][ok]                              # script 04
    np.testing.assert_array_equal(subset, (G * nnls(G[ok], (OM * V)[ok])[0] / V[:, None])[ok])


def test_plain_calibration_equals_the_copies(case):
    G, V, OM, ok = case.G, case.V, case.OM, case.ok
    measured = np.where(ok, OM, np.nan)     # Pretoria: only some filters have organic matter
    np.testing.assert_array_equal(calibrate(G, measured, V, ok)[0], G * nnls(G[ok], measured[ok] * V[ok])[0] / V[:, None])    # 10
    mass, k = calibrate(G, OM, V)                                                          # 15
    expected = nnls(G, OM * V)[0]
    np.testing.assert_array_equal(k, expected)
    np.testing.assert_array_equal(mass, G * expected / V[:, None])
    np.testing.assert_array_equal(calibrate(G, OM)[0], G * nnls(G, OM)[0])                  # 11, without volumes


def test_blank_set_search_scores_with_the_same_calibration(case):
    """14 keeps its own copy: its GPU job checks out only src/pmf/solver.py, and its checkpoints must stay resumable."""
    K = case.rng.gamma(1, 1, (40, 5))
    column = profile_match(case.F, case.H)[1]
    data = SimpleNamespace(K=K, V=case.V)
    line = module('14_every_blank_set').score_aligned(data, case.G[None], column[None], np.ones(1))[0]
    M = match_and_calibrate(case.F, case.G, case.H, K.sum(1), case.V)[3]
    assert line[0] == np.float32(np.sqrt(((M - K) ** 2).sum() / (K ** 2).sum()))
    np.testing.assert_array_equal(line[3:], (100 * M.sum(0) / M.sum()).astype(np.float32))


def test_native_epa_comparison_is_unchanged(case, tmp_path):
    import pandas as pd

    ids = np.array([f'ETAD-{i:04d}-1' for i in range(40)])
    wn = np.linspace(1520, 4000, 60)
    rng = case.rng
    G0 = case.G + rng.random(case.G.shape) * .01      # this script needs mass in every factor
    script = module('11_epa_native_run')
    K = pd.DataFrame(G0[5:35] * rng.uniform(.9, 1.1, (30, 5)) + rng.random((30, 5)) * .01, ids[5:35][::-1], script.NAMES)
    np.savez(tmp_path / 'seed.npz', G=G0, H=case.H, sample_ids=ids, features=wn.astype(str))
    mass, both, *_ = script.match(tmp_path / 'seed.npz', K, case.F, wn)
    g = pd.DataFrame(G0 * case.H.sum(1), index=ids)
    r = np.nan_to_num([[np.corrcoef(K.loc[both, a], g.loc[both, j])[0, 1] for j in g] for a in script.NAMES])
    w, _ = nnls(g.loc[both].to_numpy(), K.loc[both].sum(axis=1).to_numpy())
    np.testing.assert_array_equal(mass.to_numpy(), (g.to_numpy() * w)[:, linear_sum_assignment(-r)[1]])


def test_loader_windows_and_rows_equal_the_copies(tmp_path):
    rng = np.random.default_rng(1)
    wn = np.r_[4000., 2500., 2499.9, 2300., 2300.1, 1520., 1519.9, 1000.]
    y = rng.normal(size=(3, 8))
    np.savez(tmp_path / 'processed_scans.npz', sample_ids=np.array(['a', 'b', 'c']), wavenumbers=wn, corrected=y)
    ids, w, got = load_spectra(tmp_path)
    order = np.argsort(wn)
    np.testing.assert_array_equal(w, wn[order])
    np.testing.assert_array_equal(got, y[:, order])
    assert ids.tolist() == ['a', 'b', 'c']
    np.testing.assert_array_equal(in_windows(wn), ((wn >= 2500) & (wn <= 4000)) | ((wn >= 1520) & (wn <= 2300)))
    A, Y = rng.random((8, 3)), rng.normal(size=(4, 8))
    np.testing.assert_array_equal(nnls_rows(A, Y), np.stack([nnls(A, row)[0] for row in Y]))
