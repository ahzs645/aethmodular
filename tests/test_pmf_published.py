import csv
import json
import struct

import numpy as np
import pytest

from src.pmf.cli import main
from src.pmf.gallery import pack
from src.pmf.io import sha256
from src.pmf.published import GF, KF, build_model, score

K = np.array([100., 300., 400., 150., 200.])
BLANKS = [f'ETAD-9{i:03d}-7' for i in range(12)]


def prepared(path, G, *, site='ETAD', seed=0, shift=0., extra=None):
    rng = np.random.default_rng(seed)
    w = np.arange(1400., 4010., 5.) + shift
    centres = (3300, 2920, 1700, 3100, 1600)
    H = np.stack([np.exp(-((w - c) / s) ** 2) for c, s in zip(centres, (150, 60, 50, 200, 40))])
    X = G @ H + (0 if extra is None else extra * np.exp(-((w - 2150) / 60) ** 2))
    ids = [f'{site}-{i:04d}-1' for i in range(len(G))]
    y = np.vstack([X, rng.normal(0, 1e-4, (len(BLANKS), len(w)))])
    path.mkdir()
    np.savez(path / 'processed_scans.npz', sample_ids=np.array(ids + BLANKS), wavenumbers=w[::-1], corrected=y[:, ::-1])
    with (path / 'inventory.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['site', 'filter_id', 'status', 'date', 'volume_m3', 'lot'])
        for i, fid in enumerate(ids):
            out.writerow([site, fid, 'eligible', f'2023-{i // 28 + 1:02d}-{i % 28 + 1:02d}', 7.2, 251])
        for b in BLANKS:
            out.writerow([site, b, 'blank', '', '', 251])
    return path


def archive(path, G, k=K):
    with path.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['oldDate', *GF, *KF])
        for i, g in enumerate(G):
            out.writerow([f'2023-{i // 28 + 1:02d}-{i % 28 + 1:02d}', *g, *(g * k / 7.2)])
    return path


@pytest.fixture
def model(tmp_path):
    G = np.random.default_rng(1).gamma(1., .05, (40, 5))
    info = build_model(prepared(tmp_path / 'train', G), archive(tmp_path / 'gf.csv', G), tmp_path / 'model', blanks=BLANKS)
    return tmp_path / 'model', info


def table(path):
    with (path / 'contributions.csv').open() as f:
        return list(csv.DictReader(f))


def test_recovers_archived_contributions(model):
    _, info = model
    assert np.allclose(info['mass_coefficient_ug_per_unit'], K)
    assert min(info['reproduction']['r_by_factor']) > .999
    assert info['field_blanks_confirmed_by_authors'] is False


def test_new_filters_on_another_grid_keep_the_published_scale(tmp_path, model):
    G = np.random.default_rng(2).gamma(1., .05, (10, 5))
    result = score(prepared(tmp_path / 'new', G, shift=1.3), model[0], tmp_path / 'scored')
    got = np.array([[float(r[c]) for c in ('sea_salt_mixed_ug_m3', 'wood_burning_ug_m3', 'charcoal_ug_m3',
                                           'polluted_marine_ug_m3', 'fossil_fuel_ug_m3')] for r in table(tmp_path / 'scored')])
    assert np.allclose(got, G * K / 7.2, atol=.15)
    assert result['filters'] == 10


def test_unfamiliar_spectra_and_other_sites_are_flagged(tmp_path, model):
    G = np.random.default_rng(3).gamma(1., .05, (10, 5))
    result = score(prepared(tmp_path / 'odd', G, site='INDH', extra=.5), model[0], tmp_path / 'scored')
    assert result['status'] == 'review_required'
    assert result['fits_published_factors'] == 0
    assert {r['home_site'] for r in table(tmp_path / 'scored')} == {'False'}


def test_flat_spectrum_has_no_dominant_factor(tmp_path, model):
    G = np.random.default_rng(4).gamma(1., .05, (10, 5))
    G[0] = 0
    score(prepared(tmp_path / 'flat', G), model[0], tmp_path / 'scored')
    first = table(tmp_path / 'scored')[0]
    assert first['dominant'] == '' and first['fits_published_factors'] == 'False'


def test_rejects_wrong_archive_and_altered_model(tmp_path, model):
    G = np.random.default_rng(5).gamma(1., .05, (20, 5))
    prep = prepared(tmp_path / 'p', G)
    with pytest.raises(ValueError, match='one constant per factor'):
        build_model(prep, _broken(tmp_path / 'broken.csv', G), tmp_path / 'm', blanks=BLANKS)
    meta = json.loads((model[0] / 'model.json').read_text())
    meta['model_sha256'] = '0' * 64
    (model[0] / 'model.json').write_text(json.dumps(meta))
    assert main(['published-score', '--prepared', str(prep), '--model', str(model[0]), '--output', str(tmp_path / 's')]) == 2


def _broken(path, G):
    with path.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['oldDate', *GF, *KF])
        for i, g in enumerate(G):
            out.writerow([f'2023-{i // 28 + 1:02d}-{i % 28 + 1:02d}', *g, *(g * K * (1 + i / 10) / 7.2)])
    return path


def test_gallery_pack_contains_only_eligible_scans_and_enforces_receipts(tmp_path, model):
    folder, _ = model
    prep = prepared(tmp_path / 'batch', np.ones((3, 5)), shift=1.3, site='TEST')
    inventory = prep / 'inventory.csv'
    lines = inventory.read_text().splitlines()
    inventory.write_text('\n'.join([lines[0] + ',historical_102', *(s + ',False' for s in lines[1:])]) + '\n')
    files = {n: sha256(prep / n) for n in ('inventory.csv', 'processed_scans.npz')}
    (prep / 'preparation.json').write_text(json.dumps({'files': files}))
    out = tmp_path / 'private.pmf'
    assert pack([prep], folder, folder, out) == 3
    blob = out.read_bytes()
    size = struct.unpack_from('<I', blob)[0]
    header = json.loads(blob[4:4 + size])
    assert header['schema'] == 'aeth-fixed-pmf/1'
    assert [s['id'] for s in header['samples']] == [f'TEST-{i:04d}-1' for i in range(3)]
    offset = (4 + size + 7) // 8 * 8
    assert len(blob) == offset + 8 * (8 * header['channels'] + sum(s['n'] for s in header['samples']))
    assert not out.stat().st_mode & 0o077
    with pytest.raises(FileExistsError):
        pack([prep], folder, folder, out)
    with pytest.raises(ValueError, match='Multiple eligible'):
        pack([prep, prep], folder, folder, tmp_path / 'duplicate.pmf')
    inventory.write_text('corrupt')
    with pytest.raises(ValueError, match='checksum'):
        pack([prep], folder, folder, tmp_path / 'broken.pmf')


def test_pretoria_uncertainty_is_optional_and_does_not_export_blank_scans(tmp_path, model):
    folder, _ = model
    prep = prepared(tmp_path / 'pretoria', np.ones((3, 5)), site='ZAPR')
    inventory = prep / 'inventory.csv'
    lines = inventory.read_text().replace('ETAD-', 'ZAPR-').splitlines()
    inventory.write_text('\n'.join([lines[0] + ',historical_102', *(s + ',False' for s in lines[1:])]) + '\n')
    with np.load(prep / 'processed_scans.npz') as z:
        data = dict(z)
    data['sample_ids'] = np.char.replace(data['sample_ids'], 'ETAD-', 'ZAPR-')
    np.savez(prep / 'processed_scans.npz', **data)

    def receipt():
        files = {n: sha256(prep / n) for n in ('inventory.csv', 'processed_scans.npz')}
        (prep / 'preparation.json').write_text(json.dumps({'files': files, 'protocol': {'site': 'ZAPR'}}))

    receipt()
    out = tmp_path / 'network.pmf'
    with pytest.raises(ValueError, match='at least 13'):
        pack([prep], folder, folder, out, pretoria=True)
    data['sample_ids'] = np.append(data['sample_ids'], 'ZAPR-9900-7')
    data['corrected'] = np.vstack([data['corrected'], np.zeros_like(data['corrected'][0])])
    np.savez(prep / 'processed_scans.npz', **data)
    with inventory.open('a') as f:
        f.write('ZAPR,ZAPR-9900-7,blank,,,251,False\n')
    receipt()
    saved = tmp_path / 'site.json'
    saved.write_text(json.dumps({'schema': 'aeth-site-pmf/1'}))
    assert pack([prep], folder, folder, out, pretoria=True, site_model=saved) == 3
    blob = out.read_bytes()
    size = struct.unpack_from('<I', blob)[0]
    header = json.loads(blob[4:4 + size])
    assert header['siteModel'] == saved.read_text()
    assert len(header['pretoria']['blanks']) == 13
    with np.load(folder / 'model.npz') as m:
        grid = m['wavenumbers']
    w = data['wavenumbers'][::-1]
    expected = np.stack([np.interp(grid, w, row[::-1]) for row in data['corrected'][-13:]])
    np.testing.assert_allclose(header['pretoria']['se'], expected.std(0, ddof=1) / np.sqrt(13))
    assert len(blob) == ((size + 11) // 8) * 8 + 8 * 11 * len(grid)
    assert not out.stat().st_mode & 0o077
