"""`aeth pmf study` on two synthetic sites: calendars, fits, resume and reuse, through the gallery's own code."""
import json
import shutil
import struct

import numpy as np
import pytest

from src.pmf.cli import main
from src.pmf.io import read_records, write_table
from src.pmf.study import APP, _saved, fit_shapes, run_study
from tests.test_pmf_batch import W, SHAPES, write_model
from tests.test_pmf_native import beam

needs_gallery = pytest.mark.skipif(
    not shutil.which('node') or not (APP / 'node_modules').is_dir()
    or not (APP / 'public/data/spartan_network/index.json').is_file(),
    reason='needs Node, the gallery dependencies and the site coordinates')


def write_site(bundle, site, filters=16, seed=0):
    rng = np.random.default_rng(seed)
    scans, analyses, rows = [beam('BG', np.ones_like(W), W, 'Background')], [], []
    for i in range(1, filters + 4):
        blank = i <= 3
        y = .01 * (W - W.min()) / np.ptp(W) + rng.normal(0, 1e-4, len(W)) + (0 if blank else rng.gamma(1, .01, 5) @ SHAPES)
        month = 6 + i - 4
        scans.append(beam(str(i), 10 ** (-y), W))
        analyses.append({'Id': str(i), 'MediaId': str(i), 'AnalysisQcCode': '1', 'SampleScanId': str(i), 'BackgroundScanId': 'BG'})
        rows.append({'MediaId': str(i), 'ExternalFilterId': f'{site}-{i:04d}-1', 'ExternalFilterType': 'FB' if blank else 'PM2.5',
                     'ExternalLotId': 'L1', 'SampleVolume_m3': '' if blank else '7.2',
                     'SamplingStartDate': '' if blank else f'{2030 + month // 12}-{month % 12 + 1:02d}-10'})
    (bundle / site).mkdir(parents=True)
    for name, table in (('filters', rows), ('ftir_analysis', analyses), ('scans_base64', scans)):
        write_table(bundle / site / f'{site}_{name}.csv', table)


@needs_gallery
def test_study_from_batch_with_resume_and_reuse(tmp_path):
    for i, site in enumerate(('ETAD', 'ETBI')):
        write_site(tmp_path / 'bundle', site, seed=i)
    models = write_model(tmp_path / 'model'), write_model(tmp_path / 'other', weight=2e-3)
    batch = tmp_path / 'batch'
    assert main(['batch', '--bundle', str(tmp_path / 'bundle'), '--model', str(models[0]), '--output', str(batch), '--jobs', '2']) == 0
    dates = dict(first='2031-05', last='2031-10', months=['3', '6'], jobs=2)
    result = run_study(batch, *models, tmp_path / 'study', **dates)
    assert result['fitted'] == result['training_sets'] > 3 and result['filters'] == 32
    blob = (tmp_path / 'study/PMF-study.pmf').read_bytes()
    header = json.loads(blob[4:4 + struct.unpack_from('<I', blob)[0]])
    windows = [json.loads(t) for t in header['temporal']]
    assert [t['options']['months'] for t in windows] == ['3', '6'] and header['windowArchive'] and header['networkModel']
    assert [(p['first'], p['end']) for p in windows[0]['periods']] == [('2031-05', '2031-08'), ('2031-08', '2031-11')]
    assert all(cell is not None for row in windows[0]['periods'][1]['rows'] for cell in row['cells'])      # both sites and the pool
    assert len(windows[0]['recent']) == 4 and windows[0]['failures'] == 0

    # The same command goes on with the fits already saved and ends in the same file.
    (tmp_path / 'study/PMF-study.pmf').unlink()
    lost = sorted((tmp_path / 'study/fits').glob('*.json'))[0]
    lost.unlink()
    assert run_study(batch, *models, tmp_path / 'study', **dates)['fitted'] == 1
    assert (tmp_path / 'study/PMF-study.pmf').read_bytes() == blob
    again = run_study(batch, *models, tmp_path / 'later', **dates, reuse=[tmp_path / 'study'])
    assert (again['fitted'], again['reused']) == (0, result['training_sets'])
    with pytest.raises(FileExistsError):
        run_study(batch, *models, tmp_path / 'study', **dates)
    (tmp_path / 'study/PMF-study.pmf').unlink()
    with pytest.raises(ValueError, match='other inputs or settings'):
        run_study(batch, *models, tmp_path / 'study', **{**dates, 'months': ['3']})


def test_a_fit_of_other_spectra_is_not_reused(tmp_path):
    job = {'ids': ['A', 'B'], 'data': '1'}
    path = tmp_path / 'fit.json'
    assert not _saved(path, job)
    path.write_text(json.dumps({**job, 'library': {}}))
    assert _saved(path, job) and not _saved(path, {**job, 'data': '2'}) and not _saved(path, {**job, 'ids': ['A']})
    path.write_text('{"ids": [')
    assert not _saved(path, job)


def test_collapsed_factor_is_an_error():
    with pytest.raises(ValueError, match='collapsed'):
        fit_shapes(-np.ones((4, 6)), np.ones(6), 2, 1)
