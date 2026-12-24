"""Raw laboratory bundle to PMF scores in one step: `aeth pmf batch`.

Reads BUNDLE/SITE/SITE_{filters,ftir_analysis,scans_base64}.csv (scripts/diagnostics/aqrc_snapshot_to_bundles.py
writes that layout), leaves out the filters the repository excludes, prepares the spectra and scores them with a
saved published model. A failing site is reported and the others are kept.

The preparation keeps the strict blank rule, so its dataset.npz stays fit for a refit. Scoring with a fixed library
may also take the filters whose lot has too few field blanks, because the library brings its own weights. They are
marked in the output. Everything written here holds laboratory data: keep it outside the repository.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import csv
import importlib.util
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from . import published
from .intake import parse_date, valid_volume
from .io import fresh_directory, private_destination, read_records, sha256, write_json, write_table

SCHEMA = 'aethmodular-pmf-batch/1'
FILES = ('filters', 'ftir_analysis', 'scans_base64')
REPO = Path(__file__).resolve().parents[2]
AREA = REPO / 'research/ftir_hips_chem'
PM10_LIST = REPO / 'gallery/app/public/data/non_pm25_filters.json'
MASS = tuple(f'{k}_ug_m3' for k in published.KEYS)
COMPARED = ('date', 'lot', *MASS, 'pmf_om_ug_m3', 'relative_residual', 'fits_published_factors')
OTHER_SITES = ('Factor names were assigned for Addis Ababa. At any other site they say which Addis spectrum a filter '
               'resembles, not which source it came from, so those sites stay at review_required.')


def physical_id(filter_id):
    """ETAD-0001-1 -> ETAD-0001."""
    return filter_id.rsplit('-', 1)[0] if filter_id.count('-') == 2 else filter_id


def _research_module(name):
    spec = importlib.util.spec_from_file_location(f'_pmf_batch_{name}', AREA / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bundle_files(bundle, site):
    return [Path(bundle) / site / f'{site}_{name}.csv' for name in FILES]


def bundle_sites(bundle):
    sites = sorted(p.name for p in Path(bundle).iterdir() if bundle_files(bundle, p.name)[0].is_file())
    if not sites:
        raise ValueError('No BUNDLE/SITE/SITE_filters.csv found. Build the bundle with aqrc_snapshot_to_bundles.py')
    return sites


def site_exclusions(site, filters):
    """Filters the repository excludes, with the reason: scripts/outliers.py, the preparation example and the flat scan."""
    import pandas as pd

    outliers, config = _research_module('outliers'), _research_module('config')
    rows = read_records(filters, ('ExternalFilterId', 'SamplingStartDate'))
    table = pd.DataFrame({'filter_id': [r['ExternalFilterId'] for r in rows],
                          'date': pd.to_datetime([parse_date(r['SamplingStartDate']) for r in rows])})
    names = {v['code']: k for k, v in config.SITES.items()}
    table = outliers.apply_exclusion_flags(table, names.get(site, site))
    reasons = {r.filter_id: r.exclusion_reason for r in table[table.is_excluded].itertuples()}
    example = REPO / 'examples/pmf' / f'{site.lower()}.prepare.example.json'
    if example.is_file():
        reasons.update(json.loads(example.read_text(encoding='utf-8')).get('exclusions', {}))
    reasons.update({k: 'Flat archived scan excluded from published profile recovery and network scores'
                    for k in published.EXCLUDE_FROM_RECOVERY if k.split('-')[0] == site})
    return reasons


def archived_ids(site):
    """The 102 filters behind the published solution, so that the gallery can tell them apart."""
    if site != 'ETAD':
        return []
    config = _research_module('config')
    if not (config.ETAD_FACTOR_CONTRIBUTIONS_PATH.is_file() and config.ETAD_FILTER_ID_PATH.is_file()):
        return []
    dates = {parse_date(r['oldDate']) for r in read_records(config.ETAD_FACTOR_CONTRIBUTIONS_PATH, ('oldDate',))}
    with config.ETAD_FILTER_ID_PATH.open(newline='', encoding='utf-8-sig') as stream:
        return sorted({r['FilterId'] for r in csv.DictReader(stream) if parse_date(r['oldDate']) in dates})


def _what_is_missing(row, reason, analyses):
    missing = [] if parse_date(row['SamplingStartDate']) else ['sampling date']
    volume = row['SampleVolume_m3'].strip()
    if not valid_volume(volume):
        missing.append(f'positive sample volume (has {volume})' if volume else 'sample volume')
    if reason == published.HELD_FOR_BLANKS:
        missing.append('usable field blanks in the lot')
    elif 'retained analysis' in reason:
        retained = sum(a['AnalysisQcCode'] == '1' for a in analyses)
        missing.append(f'exactly one analysis with QC code 1 (has {retained} of {len(analyses)})')
    elif reason == 'unknown filter lot':
        missing.append('lot')
    return '; '.join(missing) or reason


def _process_site(job):
    """Prepare and score one site. Never raises: a bad table must not stop the other sites."""
    from threadpoolctl import threadpool_limits

    started = time.perf_counter()
    site, out = job['site'], Path(job['output'])
    result = {'site': site, 'status': 'failed', 'fix': [], 'reasons': [], 'to_score': [], 'dates': [],
              'summary': {}, 'error': ''}
    try:
        with threadpool_limits(limits=1):
            _prepare_and_score(job, site, out, result)
    except Exception as exc:  # noqa: BLE001 - reported per site
        result.update(status='failed', to_score=[], error=f'{type(exc).__name__}: {exc}'[:300])
    result['seconds'] = round(time.perf_counter() - started, 2)
    return result


def _prepare_and_score(job, site, out, result):
    from .prepare import prepare_native

    files = bundle_files(job['bundle'], site)
    receipt = prepare_native(*files, out / 'prep' / site, site=site, historical_ids=archived_ids(site),
                             exclusions=site_exclusions(site, files[0]))
    for name, path in zip(('filters', 'analyses', 'scans'), files):
        expected = job['hashes'].get(f'{site}/{path.name}')
        if expected and expected != receipt['sources'][name + '_sha256']:
            raise ValueError(f'{path.name} differs from the manifest of the bundle')
    inventory = read_records(out / 'prep' / site / 'inventory.csv', ('filter_id', 'status', 'reason'))

    def without_blanks(r):
        return r['status'] == 'held' and r['reason'] == published.HELD_FOR_BLANKS

    fixed = job['blanks'] == 'library'
    chosen = [r for r in inventory if r['status'] == 'eligible' or (fixed and without_blanks(r))]
    count = Counter(r['status'] for r in inventory)
    held = [r for r in inventory if r['status'] == 'held']
    undated = sum(r['reason'].startswith('invalid/missing sampling date') for r in held)
    blanks = sum(map(without_blanks, held))
    dates = sorted(r['date'] for r in chosen)
    result['to_score'] = [r['filter_id'] for r in chosen]
    result['summary'] = {
        'filters': len(inventory), 'eligible': count['eligible'], 'blank': count['blank'], 'excluded': count['excluded'],
        'held': count['held'], 'held_date_or_volume': undated, 'held_blanks': blanks,
        'held_other': len(held) - undated - blanks, 'scored': len(chosen),
        'scored_without_lot_blanks': blanks if fixed else 0, 'within_limit': '',
        'listed_pm10': sum(physical_id(r['filter_id']) in job['pm10'] for r in chosen),
        'first_date': dates[0] if dates else '', 'last_date': dates[-1] if dates else '',
        'lots': ' '.join(sorted({r['lot'] for r in chosen})),
        'instruments': ' '.join(sorted({r['instrument'] for r in chosen}))}
    result['reasons'] = [{'site': site, 'status': s, 'reason': why, 'filters': n} for (s, why), n in sorted(
        Counter((r['status'], r['reason']) for r in inventory if r['status'] in ('held', 'excluded')).items())]
    raw = {r['ExternalFilterId']: r for r in read_records(files[0])}
    analyses = {}
    for a in read_records(files[1], ('MediaId', 'AnalysisQcCode')):
        analyses.setdefault(a['MediaId'], []).append(a)
    scored = set(result['to_score'])
    for r in held:
        if r['filter_id'] not in scored:
            f = raw[r['filter_id']]
            result['fix'].append({
                'site': site, 'filter_id': r['filter_id'],
                'missing': _what_is_missing(f, r['reason'], analyses.get(f['MediaId'], [])),
                'filter_type': f['ExternalFilterType'], 'cartridge': f.get('CartridgeNumber', ''),
                'shipment': f.get('ExternalShipmentId', ''), 'lot': f['ExternalLotId'],
                'sampling_date': f['SamplingStartDate'], 'volume_m3': f['SampleVolume_m3'], 'held_because': r['reason']})
    if not chosen:
        result['status'] = 'nothing_to_score'
        return
    result['status'] = 'would_score'
    if job['dry_run']:
        return
    for key, folder in (('model', 'scores'), ('alternative', 'scores_alternative')):
        if job[key]:
            info = published.score(out / 'prep' / site, job[key], out / folder / site, home_site=job['home_site'],
                                   score_held_for_blanks=fixed)
            if info['filters'] != len(chosen):
                raise ValueError('The number of scored filters differs from the preparation')
            result['summary']['within_limit' if key == 'model' else 'within_limit_alternative'] = info['fits_published_factors']
            if key == 'model':
                result['status'] = info['status']


def read_scores(folder):
    """Contributions of an earlier batch, or of a folder with SITE/contributions.csv below it, and the models used."""
    folder = Path(folder).expanduser()
    tables = [folder / 'contributions.csv'] if (folder / 'contributions.csv').is_file() else sorted(
        [*folder.glob('*/contributions.csv')] or [*folder.glob('scores/*/contributions.csv')])
    if not tables:
        raise ValueError('--previous holds no contributions.csv')
    rows = {}
    for table in tables:
        for r in read_records(table, ('site', 'filter_id'), unique='filter_id'):
            if r['filter_id'] in rows:
                raise ValueError(f'--previous repeats {r["filter_id"]}')
            rows[r['filter_id']] = r
    receipts = [t.parent / name for t in tables for name in ('batch.json', 'manifest.json')]
    models = {json.loads(p.read_text(encoding='utf-8')).get('model_sha256') for p in receipts if p.is_file()}
    return rows, models - {None}


def _same(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= 1e-9 * max(abs(x), abs(y)) + 1e-12


def compare(rows, previous, sites):
    """What changed since the earlier batch: one record per new, changed or no longer scored filter."""
    changes = []
    for r in rows:
        old = previous.get(r['filter_id'])
        parts = [] if old is None else [f'{c}: {old[c]} -> {r[c]}' for c in COMPARED if c in old and not _same(str(r[c]), old[c])]
        if old is None or parts:
            changes.append({'change': 'changed' if parts else 'new', 'what_changed': '; '.join(parts), **r})
    now = {r['filter_id'] for r in rows}
    changes += [{'change': 'no longer scored', 'what_changed': '', **{k: old.get(k, '') for k in rows[0]}}
                for fid, old in sorted(previous.items()) if rows and fid not in now and old['site'] in sites]
    return changes


def _gather(out, folder, results, pm10):
    rows = []
    for r in results:
        path = out / folder / r['site'] / 'contributions.csv'
        if r['status'] in ('passed', 'review_required') and path.is_file():
            rows += [{**x, 'listed_pm10': physical_id(x['filter_id']) in pm10} for x in read_records(path)]
    return rows


def _table(rows, columns):
    lines = ['| ' + ' | '.join(columns.values()) + ' |', '|' + ' --- |' * len(columns)]
    return lines + ['| ' + ' | '.join(str(r.get(c, '')) for c in columns) + ' |' for r in rows]


def _report(result, summaries, home_site, blanks, gallery, dry_run):
    total = {k: sum(int(s.get(k) or 0) for s in summaries) for k in (
        'filters', 'scored', 'within_limit', 'scored_without_lot_blanks', 'held_date_or_volume', 'listed_pm10', 'held')}
    verb = 'would be scored' if dry_run else 'scored'
    lines = [f'# PMF batch{" (dry run, nothing written)" if dry_run else ""}', '',
             f'{len(summaries)} sites, {total["filters"]} filters, {total["scored"]} {verb}'
             + ('' if dry_run else f', {total["within_limit"]} within the residual limit') + f', {result["seconds"]} s.']
    failed = [s for s in summaries if s['status'] == 'failed']
    if failed:
        lines += ['', f'**{len(failed)} site(s) failed. The others are complete.**', *(f'- {s["site"]}: {s["error"]}' for s in failed)]
    lines += ['', *_table(summaries, {
        'site': 'Site', 'status': 'Status', 'scored': 'To score' if dry_run else 'Scored', 'scored_without_lot_blanks': 'Too few lot blanks', 'within_limit': 'Within limit',
        'blank': 'Blank', 'excluded': 'Excluded', 'held': 'Held',
        **({'new': 'New', 'changed': 'Changed', 'gone': 'No longer scored'} if 'new' in summaries[0] else {}),
        'first_date': 'First', 'last_date': 'Last', 'lots': 'Lots', 'instruments': 'Instruments'}), '']
    if any(s['site'] != home_site for s in summaries):
        lines.append(f'- {OTHER_SITES}')
    if blanks == 'library':
        lines.append(f'- {total["scored_without_lot_blanks"]} filters have too few usable field blanks in their lot. The fixed library '
                     'scores them with its own weights (column too_few_lot_blanks). A refit still leaves them out.')
    lines.append(f'- {total["held_date_or_volume"]} held filters lack a sampling date or volume. fix_list.csv says what is missing.')
    if total['listed_pm10']:
        lines.append(f'- {total["listed_pm10"]} filter(s) are PM10 in the gallery list although the laboratory table says PM2.5 '
                     '(column listed_pm10). The gallery leaves them out of its network comparisons.')
    lines += [f'- {w}' for w in result['warnings']]
    if gallery:
        lines.append('- The gallery file holds the eligible filters only, because the browser can refit from it.')
    lines.append('- Shares are of organic matter, not of PM2.5. These files hold laboratory data: keep them out of the repository.')
    return '\n'.join(lines) + '\n'


def run_batch(bundle, model, output=None, *, sites=('all',), alternative=None, home_site='ETAD', blanks='library',
              previous=None, gallery=False, dry_run=False, jobs=4):
    """Prepare and score the sites of a bundle. Returns the record written to batch.json, plus the summary text."""
    started = time.perf_counter()
    if blanks not in ('library', 'strict'):
        raise ValueError("blanks must be 'library' or 'strict'")
    if int(jobs) != jobs or jobs < 1:
        raise ValueError('Use at least one job')
    if output is None and not dry_run:
        raise ValueError('Choose an --output folder, or use --dry-run')
    if gallery and not alternative:
        raise ValueError('The gallery file compares two weightings: add --alternative MODEL')
    if output is not None:
        output = private_destination(output)
        if output.exists():
            raise FileExistsError(f'{output} exists; a batch never overwrites one')
    bundle = Path(bundle).expanduser()
    available = bundle_sites(bundle)
    wanted = available if list(sites) == ['all'] else list(dict.fromkeys(sites))
    unknown = sorted(set(wanted) - set(available))
    if unknown:
        raise ValueError(f'Not in the bundle: {", ".join(unknown)}. It has {", ".join(available)}')
    wanted.sort(key=lambda s: (s != home_site, s))
    models = {'model': Path(model).expanduser(), 'alternative': Path(alternative).expanduser() if alternative else None}
    info = {k: published.read_model(p)[0] for k, p in models.items() if p}
    before, old_models = read_scores(previous) if previous else ({}, set())
    manifest = bundle / 'manifest.json'
    hashes = {f['File']: f['SHA256'].lower() for f in json.loads(manifest.read_text(encoding='utf-8-sig')).get('Files', [])} \
        if manifest.is_file() else {}
    pm10 = set(json.loads(PM10_LIST.read_text(encoding='utf-8'))['ids']) if PM10_LIST.is_file() else set()
    warnings = [] if hashes else ['The bundle has no manifest.json, so its files were not checked against one.']
    if before and old_models and info['model']['model_sha256'] not in old_models:
        warnings.append('The earlier batch used a different model, so changed values can come from the model.')
    with TemporaryDirectory() as scratch:
        out = Path(scratch) if dry_run else fresh_directory(output)
        out.chmod(0o700)
        (out / 'prep').mkdir()
        job = dict(bundle=bundle, output=out, home_site=home_site, blanks=blanks, dry_run=dry_run, hashes=hashes, pm10=pm10, **models)
        results = _run([dict(job, site=s) for s in wanted], jobs)
        rows = [] if dry_run else _gather(out, 'scores', results, pm10)
        done = {r['site'] for r in results if r['status'] != 'failed'}
        changes = compare(rows, before, done) if previous and rows else []
        summaries = []
        for r in results:
            s = {'site': r['site'], 'status': r['status'], **r['summary'], 'seconds': r['seconds'], 'error': r['error']}
            if previous:
                kinds = Counter(c['change'] for c in changes if c['site'] == r['site'])
                s.update(new=len(set(r['to_score']) - set(before)), changed='' if dry_run else kinds['changed'],
                         gone='' if r['status'] == 'failed' else
                         sum(v['site'] == r['site'] for v in before.values()) - len(set(r['to_score']) & set(before)))
            summaries.append(s)
        bad = sum(r['status'] == 'failed' for r in results)
        scored = sum(len(r['to_score']) for r in results)
        result = {'schema': SCHEMA, 'operation': 'batch', 'dry_run': dry_run,
                  'status': 'failed' if not scored else 'partial' if bad else 'passed',
                  'bundle': bundle.name, 'model_sha256': info['model']['model_sha256'], 'home_site': home_site,
                  'alternative_sha256': info['alternative']['model_sha256'] if alternative else None,
                  'blank_policy': blanks, 'previous': bool(previous), 'sites': summaries, 'warnings': warnings,
                  'notes': OTHER_SITES}
        fix = [f for r in results for f in r['fix']]
        if not dry_run:
            # Alphabetical, so that the file does not depend on the home site.
            packed = [out / 'prep' / r['site'] for r in sorted(results, key=lambda r: r['site'])
                      if r['status'] in ('passed', 'review_required') and r['summary']['eligible']]
            if gallery and packed:
                from .gallery import PRETORIA_BLANKS, pack
                counts = {r['site']: r['summary'].get('blank', 0) for r in results if r['status'] != 'failed'}
                try:
                    result['gallery_filters'] = pack(packed, models['model'], models['alternative'], out / 'PMF-batch.pmf',
                                                     pretoria=counts.get('ZAPR', 0) >= PRETORIA_BLANKS)
                except (ValueError, OSError) as exc:
                    # The scores are already safe. Report the missing gallery file instead of losing them.
                    warnings.append(f'The gallery file was not written: {exc}')
                    result['status'] = 'partial'
            if rows:
                write_table(out / 'contributions.csv', rows)
            if alternative and rows:
                write_table(out / 'contributions_alternative.csv', _gather(out, 'scores_alternative', results, pm10))
            if previous:
                write_table(out / 'new_or_changed.csv', changes, ['change', 'what_changed', *(rows[0] if rows else ())])
            write_table(out / 'sites.csv', summaries)
            write_table(out / 'reasons.csv', [x for r in results for x in r['reasons']], ['site', 'status', 'reason', 'filters'])
            write_table(out / 'fix_list.csv', fix, ['site', 'filter_id', 'missing', 'filter_type', 'cartridge', 'shipment',
                                                    'lot', 'sampling_date', 'volume_m3', 'held_because'])
        result['seconds'] = round(time.perf_counter() - started, 1)
        text = _report(result, summaries, home_site, blanks, 'gallery_filters' in result, dry_run)
        if not dry_run:
            (out / 'summary.md').write_text(text, encoding='utf-8')
            result['files'] = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
            write_json(out / 'batch.json', result)
    return {**result, 'text': text}


def _run(jobs_, workers):
    if workers == 1:
        return [_process_site(j) for j in jobs_]
    results = {}
    with ProcessPoolExecutor(min(workers, len(jobs_)), mp_context=get_context('spawn')) as pool:
        for job, future in [(j, pool.submit(_process_site, j)) for j in jobs_]:
            try:
                results[job['site']] = future.result()
            except BrokenProcessPool:
                pass
    for job in jobs_:
        # A killed worker takes the whole pool with it. Give each unfinished site a process of its own.
        if job['site'] not in results:
            for folder in ('prep', 'scores', 'scores_alternative'):
                shutil.rmtree(Path(job['output']) / folder / job['site'], ignore_errors=True)
            with ProcessPoolExecutor(1, mp_context=get_context('spawn')) as pool:
                try:
                    results[job['site']] = pool.submit(_process_site, job).result()
                except BrokenProcessPool:
                    results[job['site']] = {'site': job['site'], 'status': 'failed', 'fix': [], 'reasons': [], 'to_score': [],
                                            'summary': {}, 'seconds': 0, 'error': 'The process was stopped, possibly for lack of memory'}
    return [results[j['site']] for j in jobs_]
