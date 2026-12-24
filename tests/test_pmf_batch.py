"""`aeth pmf batch` on synthetic native scans: blank policy, held filters, earlier batches and failing sites."""
import csv
import json

import numpy as np
import pytest

from src.pmf import published
from src.pmf.batch import REPO, compare, physical_id, site_exclusions
from src.pmf.cli import main
from src.pmf.io import load_dataset, sha256, write_json, write_table
from tests.test_pmf_native import beam

W = np.linspace(3998, 1426, 900)
CENTRES = ((3300, 150), (2920, 60), (1700, 50), (3100, 200), (1600, 40))
SHAPES = np.stack([np.exp(-(((W - c) / s) ** 2)) for c, s in CENTRES])


def write_site(bundle, site, *, seed=0, volume=7.2):
    """Eight PM2.5 filters in lot L1 with three blanks, one in lot L2 without any, and three with gaps."""
    rng = np.random.default_rng(seed)
    scans, analyses, filters = [beam('BG', np.ones_like(W), W, 'Background')], [], []
    for i in range(1, 16):
        kind = 'FB' if i <= 3 else 'PM10' if i == 4 else 'PM2.5'
        y = 0.01 * (W - W.min()) / np.ptp(W) + rng.normal(0, 1e-4, len(W))
        if kind != 'FB':
            y = y + rng.uniform(0.002, 0.02, 5) @ SHAPES
        fid = f'{site}-{i:04d}-{(i - 1) % 8 + 1}'
        scans.append(beam(str(i), 10 ** (-y), W))
        analyses.append({'Id': f'A{i}', 'MediaId': str(i), 'AnalysisQcCode': '1', 'SampleScanId': str(i),
                         'BackgroundScanId': 'BG', 'InstrumentId': '1', 'AnalysisDate': '2031-01-01'})
        filters.append({'MediaId': str(i), 'ExternalFilterId': fid, 'ExternalFilterType': kind, 'ExternalLotId': 'L1',
                        'SampleVolume_m3': '' if kind == 'FB' else str(volume), 'CartridgeNumber': f'{site}-001',
                        'SamplingStartDate': '' if kind == 'FB' else f'2030-10-{i:02d}T00:00:00.0000000'})
    filters[11]['ExternalLotId'] = 'L2'
    filters[12]['SampleVolume_m3'] = ''
    filters[13].update(SampleVolume_m3='0.0', SamplingStartDate='')
    analyses[14]['AnalysisQcCode'] = '2'
    folder = bundle / site
    folder.mkdir(parents=True)
    for name, rows in (('filters', filters), ('ftir_analysis', analyses), ('scans_base64', scans)):
        write_table(folder / f'{site}_{name}.csv', rows)


def write_model(folder, weight=1e-3):
    folder.mkdir()
    grid = W[::-1]
    keep = published.in_windows(grid)
    np.savez(folder / 'model.npz', profiles=SHAPES[:, ::-1][:, keep], wavenumbers=grid[keep],
             weights=weight * np.linspace(1, 2, keep.sum()), mass_coefficients=np.arange(1.0, 6) * 100, residual_limit=0.2)
    write_json(folder / 'model.json', {'schema': published.SCHEMA, 'factors': list(published.FACTORS),
                                       'field_blanks': ['ETAD-0039-7', 'ETAD-0047-7'],
                                       'model_sha256': sha256(folder / 'model.npz')})
    return folder


@pytest.fixture
def lab(tmp_path):
    for i, site in enumerate(('ETAD', 'ETBI')):
        write_site(tmp_path / 'bundle', site, seed=i)
    write_model(tmp_path / 'model')
    return tmp_path


def run(lab, output, *extra):
    return main(['batch', '--bundle', str(lab / 'bundle'), '--model', str(lab / 'model'), '--jobs', '1',
                 *(['--output', str(lab / output)] if output else []), *map(str, extra)])


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def test_fixed_library_scores_filters_without_lot_blanks_and_marks_them(lab, capsys):
    assert run(lab, 'out') == 0
    rows = table(lab / 'out/contributions.csv')
    marked = [r['filter_id'] for r in rows if r['too_few_lot_blanks'] == 'True']
    assert marked == ['ETAD-0012-4', 'ETBI-0012-4'] and len(rows) == 16
    # A refit reads the preparation, which keeps the strict rule.
    assert 'ETAD-0012-4' not in load_dataset(lab / 'out/prep/ETAD/dataset.npz').sample_ids
    sites = {r['site']: r for r in table(lab / 'out/sites.csv')}
    assert sites['ETAD']['status'] == 'passed' and sites['ETBI']['status'] == 'review_required'
    assert (sites['ETAD']['eligible'], sites['ETAD']['scored'], sites['ETAD']['blank'], sites['ETAD']['excluded']) == ('7', '8', '3', '1')
    said = capsys.readouterr().out
    assert 'not which source it came from' in said and '2 filters have too few usable field blanks' in said

    assert run(lab, 'strict', '--blanks', 'strict') == 0
    strict = {r['filter_id']: r for r in table(lab / 'strict/contributions.csv')}
    assert len(strict) == 14 and 'ETAD-0012-4' not in strict
    for r in rows:
        if r['filter_id'] in strict:
            assert all(r[c] == v for c, v in strict[r['filter_id']].items())
    held = {r['filter_id']: r['missing'] for r in table(lab / 'strict/fix_list.csv')}
    assert held['ETAD-0012-4'] == 'usable field blanks in the lot'


def test_preparation_uses_the_reason_the_scoring_looks_for(lab):
    assert run(lab, 'out', '--sites', 'ETAD') == 0
    held = [r['filter_id'] for r in table(lab / 'out/prep/ETAD/inventory.csv') if r['reason'] == published.HELD_FOR_BLANKS]
    assert held == ['ETAD-0012-4']
    published.score(lab / 'out/prep/ETAD', lab / 'model', lab / 'plain')
    plain = table(lab / 'plain/contributions.csv')
    assert len(plain) == 7 and 'too_few_lot_blanks' not in plain[0]


def test_fix_list_says_what_is_missing(lab):
    assert run(lab, 'out', '--sites', 'ETBI') == 0
    assert {r['filter_id']: r['missing'] for r in table(lab / 'out/fix_list.csv')} == {
        'ETBI-0013-5': 'sample volume',
        'ETBI-0014-6': 'sampling date; positive sample volume (has 0.0)',
        'ETBI-0015-7': 'exactly one analysis with QC code 1 (has 0 of 1)'}


def test_previous_batch_reports_new_changed_and_missing_filters(lab):
    assert run(lab, 'first') == 0
    path = lab / 'bundle/ETAD/ETAD_filters.csv'
    rows = table(path)
    rows[4]['SampleVolume_m3'] = '3.6'       # ETAD-0005-5: half the volume, twice the concentration
    rows[5]['SamplingStartDate'] = ''        # ETAD-0006-6: no longer usable
    rows[12]['SampleVolume_m3'] = '7.2'      # ETAD-0013-5: the volume arrived
    write_table(path, rows)
    assert run(lab, 'second', '--previous', lab / 'first') == 0
    changes = {r['filter_id']: r for r in table(lab / 'second/new_or_changed.csv')}
    assert {k: v['change'] for k, v in changes.items()} == {
        'ETAD-0005-5': 'changed', 'ETAD-0013-5': 'new', 'ETAD-0006-6': 'no longer scored'}
    assert 'pmf_om_ug_m3: ' in changes['ETAD-0005-5']['what_changed'] and 'relative_residual' not in changes['ETAD-0005-5']['what_changed']
    site = table(lab / 'second/sites.csv')[0]
    assert (site['new'], site['changed'], site['gone']) == ('1', '1', '1')
    # An unchanged bundle reports nothing. A folder with one contributions table per site works as well.
    assert run(lab, 'third', '--previous', lab / 'second/scores') == 0
    assert table(lab / 'third/new_or_changed.csv') == []


def test_one_failing_site_keeps_the_others(lab, capsys):
    write_site(lab / 'bundle', 'INDH', seed=3)
    (lab / 'bundle/INDH/INDH_scans_base64.csv').write_text('Id,Data\n1\n')
    assert run(lab, 'first', '--sites', 'ETAD', 'ETBI') == 0
    assert run(lab, 'out', '--previous', lab / 'first') == 3
    status = {r['site']: r for r in table(lab / 'out/sites.csv')}
    assert status['INDH']['status'] == 'failed' and 'Ragged' in status['INDH']['error']
    assert len(table(lab / 'out/contributions.csv')) == 16
    assert 'INDH: ValueError' in capsys.readouterr().out
    assert run(lab, 'none', '--sites', 'INDH') == 2
    assert table(lab / 'none/sites.csv')[0]['status'] == 'failed'


def test_changed_source_file_fails_the_manifest_check(lab):
    files = [{'File': f'{s}/{s}_{n}.csv', 'SHA256': sha256(lab / f'bundle/{s}/{s}_{n}.csv').upper()}
             for s in ('ETAD', 'ETBI') for n in ('filters', 'ftir_analysis', 'scans_base64')]
    files[0]['SHA256'] = 'F' * 64
    write_json(lab / 'bundle/manifest.json', {'Files': files})
    assert run(lab, 'out') == 3
    failed = [r for r in table(lab / 'out/sites.csv') if r['status'] == 'failed']
    assert [r['site'] for r in failed] == ['ETAD'] and 'differs from the manifest' in failed[0]['error']


def test_dry_run_writes_nothing(lab, capsys):
    before = sorted(lab.rglob('*'))
    assert run(lab, None, '--dry-run') == 0
    assert run(lab, 'out', '--dry-run') == 0
    assert sorted(lab.rglob('*')) == before
    assert '16 would be scored' in capsys.readouterr().out


def test_refuses_repository_existing_and_unknown(lab, capsys):
    inside = REPO / 'runs/private-batch'
    assert main(['batch', '--bundle', str(lab / 'bundle'), '--model', str(lab / 'model'), '--output', str(inside)]) == 2
    assert not inside.exists() and 'outside the repository' in capsys.readouterr().err
    (lab / 'link').symlink_to(REPO / 'docs')
    assert run(lab, 'link/batch') == 2 and not (REPO / 'docs/batch').exists()
    (lab / 'there').mkdir()
    assert run(lab, 'there') == 2
    assert run(lab, 'out', '--sites', 'XXXX') == 2 and 'Not in the bundle: XXXX' in capsys.readouterr().err
    assert run(lab, 'out', '--gallery') == 2
    assert run(lab, None) == 2 and not (lab / 'out').exists()


def test_home_site_alternative_and_gallery_file_in_parallel(lab):
    write_model(lab / 'other', weight=2e-3)
    code = main(['batch', '--bundle', str(lab / 'bundle'), '--model', str(lab / 'model'), '--alternative', str(lab / 'other'),
                 '--gallery', '--home-site', 'ETBI', '--jobs', '2', '--output', str(lab / 'out')])
    assert code == 0
    record = json.loads((lab / 'out/batch.json').read_text())
    assert [(s['site'], s['status']) for s in record['sites']] == [('ETBI', 'passed'), ('ETAD', 'review_required')]
    assert record['gallery_filters'] == 14 and (lab / 'out/PMF-batch.pmf').stat().st_mode & 0o077 == 0
    assert len(table(lab / 'out/contributions_alternative.csv')) == 16
    assert (lab / 'out').stat().st_mode & 0o077 == 0


def test_repository_exclusions_reach_the_batch(tmp_path):
    write_table(tmp_path / 'f.csv', [{'ExternalFilterId': 'ETAD-0001-1', 'SamplingStartDate': '2030-01-01'}])
    addis = site_exclusions('ETAD', tmp_path / 'f.csv')
    assert set(published.EXCLUDE_FROM_RECOVERY) | {'ETAD-0158-6'} == set(addis) and all(addis.values())
    assert site_exclusions('ZAPR', tmp_path / 'f.csv') == {}
    # A dated entry of scripts/outliers.py: this Delhi filter, not another one of the same day.
    write_table(tmp_path / 'g.csv', [{'ExternalFilterId': i, 'SamplingStartDate': '2024-06-12'} for i in ('INDH-0169-1', 'INDH-0999-1')])
    assert list(site_exclusions('INDH', tmp_path / 'g.csv')) == ['INDH-0169-1']


def test_compare_ignores_rounding_in_the_last_digits():
    row = {'site': 'ETAD', 'filter_id': 'ETAD-0001-1', 'date': '2030-01-01', 'lot': '1', 'pmf_om_ug_m3': '1.0000000000000002'}
    old = {**row, 'pmf_om_ug_m3': '1.0'}
    full = {c: row.get(c, '0') for c in ('site', 'filter_id', 'date', 'lot', 'pmf_om_ug_m3', 'relative_residual', 'fits_published_factors',
                                         *(f'{k}_ug_m3' for k in published.KEYS))}
    assert compare([full], {'ETAD-0001-1': old}, {'ETAD'}) == []
    assert physical_id('ETAD-0001-1') == physical_id('ETAD-0001') == 'ETAD-0001'
