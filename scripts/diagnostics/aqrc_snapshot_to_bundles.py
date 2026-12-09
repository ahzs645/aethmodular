"""Turn a full AQRC snapshot into the FTIR and HIPS network bundles the gallery reads.

aqrc_snapshot_export.py saves one CSV per database table. The gallery
(gallery/data/export_spartan_network.py, audit_spartan_update.py) reads the
layout of the October Windows exports instead:

    spartan_ftir_network_<stamp>/<SITE>/<SITE>_{filters,ftir_analysis,scans_base64}.csv
    spartan_hips_network_<stamp>/{hips_*,spartan_Filters,spartan_Sites,spartan_hips_raw_all}.csv

Both with a manifest.json of file sizes and SHA-256. This script builds those two
folders from a snapshot, choosing rows the same way the October session did:
per site, every spartan.Filters row at that site, every ftir.SampleAnalysis on
those filters and every scan they reference. Filters with no site (lab blanks,
standards) have no site folder, as in October. Whole tables are copied byte for
byte. The public ChemSpec mirror (data/spartan/raw/FilterBased) is copied into
the HIPS bundle for the update audit, with its own hashes.

    uv run python scripts/diagnostics/aqrc_snapshot_to_bundles.py \
        --snapshot ~/Downloads/aqrc_networks_snapshot_20261203 --out ~/Downloads

The snapshot's own manifest is checked first. Output is private source data:
keep it out of Git.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
csv.field_size_limit(sys.maxsize)

HIPS_TABLES = ['AnalysisFlags', 'AnalysisTypes', 'Calibrations', 'CalibrationSetFilters', 'CalibrationSets',
               'Instruments', 'QcSamples', 'QcSampleTypes', 'Results', 'ResultTypes', 'SampleAnalysis']


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write(path: Path, columns: list[str], rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(columns)
        for row in rows:
            w.writerow([row[c] for c in columns])
    if len(read(path)[1]) != len(rows):
        raise ValueError(f'CSV round trip lost rows: {path}')
    return len(rows)


def verify_snapshot(snap: Path) -> None:
    _, files = read(snap / '_manifest.csv')
    for item in files:
        p = snap / item['file']
        if p.stat().st_size != int(item['bytes']) or sha256(p) != item['sha256']:
            raise ValueError(f'Snapshot checksum mismatch: {item["file"]}')


def file_list(folder: Path) -> list[dict]:
    return [dict(File=p.relative_to(folder).as_posix(), Bytes=p.stat().st_size, SHA256=sha256(p).upper())
            for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'manifest.json']


def by_int(rows, key='Id'):
    return sorted(rows, key=lambda r: int(r[key]))


def build_ftir(snap: Path, out: Path, receipt: dict) -> dict:
    _, sites = read(snap / 'spartan.Sites.csv')
    fcols, filters = read(snap / 'spartan.Filters.csv')
    acols, analyses = read(snap / 'ftir.SampleAnalysis.csv')
    scols, scans = read(snap / 'ftir.Scan.csv')
    code = {s['Id']: s['SiteCode'] for s in sites}
    scan_by_id = {s['Id']: s for s in scans}
    filters_at = defaultdict(list)
    for f in filters:
        if f['SiteId']:
            filters_at[code[f['SiteId']]].append(f)
    media_site = {f['MediaId']: code[f['SiteId']] for f in filters if f['SiteId']}
    analyses_at = defaultdict(list)
    for a in analyses:
        if a['MediaId'] in media_site:
            analyses_at[media_site[a['MediaId']]].append(a)

    counts, inventory, coverage = [], [], []
    for site in sorted(c for c in filters_at if analyses_at.get(c)):
        if not (len(site) == 4 and site.isalnum() and site.isupper()):
            raise ValueError(f'Unexpected site code {site}')
        fs, an = by_int(filters_at[site], 'MediaId'), by_int(analyses_at[site])
        ids = {a['SampleScanId'] for a in an} | {a['BackgroundScanId'] for a in an}
        missing = [i for i in ids if i not in scan_by_id]
        if missing:
            raise ValueError(f'{site}: {len(missing)} referenced scans missing from the snapshot')
        sc = by_int([scan_by_id[i] for i in ids])
        d = out / site
        counts.append(dict(Site=site, Filters=write(d / f'{site}_filters.csv', fcols, fs),
                           Analyses=write(d / f'{site}_ftir_analysis.csv', acols, an),
                           Scans=write(d / f'{site}_scans_base64.csv', scols, sc)))
        inventory.append(dict(SiteCode=site, Filters=len(fs), FtirFilters=len({a['MediaId'] for a in an}),
                              Analyses=len(an), PairedAnalyses=sum(bool(a['SampleScanId'] and a['BackgroundScanId']) for a in an)))
        kind = {f['MediaId']: f for f in fs}
        groups = defaultdict(list)
        for a in an:
            groups[kind[a['MediaId']]['ExternalFilterType']].append(a)
        for t, rows in sorted(groups.items()):
            dates = sorted(kind[a['MediaId']]['SamplingStartDate'] for a in rows if kind[a['MediaId']]['SamplingStartDate'])
            coverage.append(dict(SiteCode=site, ExternalFilterType=t, Filters=len({a['MediaId'] for a in rows}),
                                 Analyses=len(rows), FirstSample=dates[0] if dates else '', LastSample=dates[-1] if dates else ''))
    write(out / 'export_counts.csv', ['Site', 'Filters', 'Analyses', 'Scans'], counts)
    write(out / 'inventory.csv', list(inventory[0]), inventory)
    write(out / 'filter_type_coverage.csv', list(coverage[0]), coverage)
    files = file_list(out)
    unassigned = sum(a['MediaId'] not in media_site for a in analyses)
    manifest = dict(CreatedUtc=dt.datetime.now(dt.timezone.utc).isoformat(), Database=receipt['database'],
                    SourceSnapshot=receipt['source'], SourceSnapshotFinishedUtc=receipt['finished_utc'],
                    Sites=len(counts), Filters=sum(c['Filters'] for c in counts),
                    Analyses=sum(c['Analyses'] for c in counts), ScanRows=sum(c['Scans'] for c in counts),
                    AnalysesWithoutSite=unassigned, AllReferencedScansPresent=True, CsvRowsRoundTripVerified=True,
                    SourceBytes=sum(f['Bytes'] for f in files), Files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def build_hips(snap: Path, out: Path, receipt: dict, public: Path | None) -> dict:
    out.mkdir(parents=True)
    tables = []
    for name in HIPS_TABLES:
        shutil.copyfile(snap / f'hips.{name}.csv', out / f'hips_{name}.csv')
        tables.append(dict(Table=name, Rows=len(read(out / f'hips_{name}.csv')[1])))
    for name in ['Filters', 'Sites']:
        shutil.copyfile(snap / f'spartan.{name}.csv', out / f'spartan_{name}.csv')
    write(out / 'counts.csv', ['Table', 'Rows'], tables)

    _, sites = read(out / 'spartan_Sites.csv')
    _, filters = read(out / 'spartan_Filters.csv')
    _, ha = read(out / 'hips_SampleAnalysis.csv')
    rcols, results = read(out / 'hips_Results.csv')
    _, fa = read(snap / 'ftir.SampleAnalysis.csv')
    code = {s['Id']: s['SiteCode'] for s in sites}
    media = {f['MediaId']: f for f in filters}
    ha_by_id = {a['Id']: a for a in ha}
    ftir_n, hips_n = Counter(a['MediaId'] for a in fa), Counter(a['MediaId'] for a in ha)
    inv = [dict(SiteCode=code[f['SiteId']], ExternalFilterId=f['ExternalFilterId'], MediaId=f['MediaId'],
                ExternalFilterType=f['ExternalFilterType'], SamplingStartDate=f['SamplingStartDate'],
                FtirAnalyses=ftir_n[f['MediaId']], HipsAnalyses=hips_n[f['MediaId']])
           for f in by_int(filters, 'MediaId') if f['SiteId']]
    write(out / 'filter_inventory.csv', list(inv[0]), inv)
    orphans = sum(r['SampleAnalysisId'] not in ha_by_id for r in results)
    write(out / 'integrity.csv', ['OrphanHipsResults'], [dict(OrphanHipsResults=orphans)])
    raw = []
    for r in results:
        a = ha_by_id.get(r['SampleAnalysisId'])
        f = media.get(a['MediaId']) if a else None
        if f and f['SiteId']:
            raw.append(dict(SiteCode=code[f['SiteId']], ExternalFilterId=f['ExternalFilterId'],
                            ExternalLotId=f['ExternalLotId'], SamplingStartDate=f['SamplingStartDate'],
                            MediaId=a['MediaId'], **r))
    write(out / 'spartan_hips_raw_all.csv',
          ['SiteCode', 'ExternalFilterId', 'ExternalLotId', 'SamplingStartDate', 'MediaId', *rcols], raw)
    if public and public.is_dir():
        for sub in ['ChemSpecPM25', 'ChemSpecPM10']:
            shutil.copytree(public / sub, out / 'public_chemspec' / sub)
    files = file_list(out)
    manifest = dict(RetrievedUtc=receipt['finished_utc'], CreatedUtc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    Database=receipt['database'], SourceSnapshot=receipt['source'], HipsTables=tables,
                    SpartanResultRows=len(raw), SpartanSampleFilters=len(inv), OrphanHipsResults=orphans,
                    PublicChemSpec=('copied from the local public mirror ' + public.relative_to(ROOT).as_posix())
                    if public and public.is_dir() else None,
                    Files=files)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--snapshot', type=Path, required=True, help='folder written by aqrc_snapshot_export.py')
    ap.add_argument('--out', type=Path, required=True, help='parent folder for the two new bundles')
    ap.add_argument('--public-dir', type=Path, default=ROOT / 'data/spartan/raw/FilterBased')
    args = ap.parse_args()
    snap = args.snapshot.expanduser()
    verify_snapshot(snap)
    meta = json.loads((snap / '_receipt.json').read_text())
    if meta['database'] != 'Networks_1_0':
        raise ValueError('Bundles are defined for Networks_1_0 only')
    stamp = dt.datetime.fromisoformat(meta['finished_utc'].replace('Z', '+00:00')).strftime('%Y%m%d_%H%M%S')
    receipt = dict(database=meta['database'], finished_utc=meta['finished_utc'], source=snap.name)
    ftir_out = args.out.expanduser() / f'spartan_ftir_network_{stamp}'
    hips_out = args.out.expanduser() / f'spartan_hips_network_{stamp}'
    for p in (ftir_out, hips_out):
        if p.exists():
            raise FileExistsError(f'{p} exists; bundles are never overwritten')
    ftir_out.mkdir(parents=True)
    f = build_ftir(snap, ftir_out, receipt)
    h = build_hips(snap, hips_out, receipt, args.public_dir)
    print(f'FTIR {ftir_out}: {f["Sites"]} sites, {f["Filters"]} filters, {f["Analyses"]} analyses '
          f'({f["AnalysesWithoutSite"]} on filters without a site left out), {f["ScanRows"]} scans')
    print(f'HIPS {hips_out}: {h["SpartanResultRows"]} SPARTAN result rows, {h["SpartanSampleFilters"]} filters, '
          f'{h["OrphanHipsResults"]} orphan results')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
