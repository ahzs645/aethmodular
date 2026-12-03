"""Full read-only snapshot of an AQRC database through the guarded SQL bridge.

Exports every visible base table (except account tables) to one CSV each, in
primary-key order, with the same cell conventions as the October Windows
exports: SQL NULL -> empty string, binary -> base64, values as the bridge's
text. Each table is paged, checked for truncated cells, and its CSV row count
is compared with COUNT_BIG(*) taken in the same run. A manifest records
file sizes, SHA-256, exact row counts and every query text; the receipt has
the UTC time and database name, never the endpoint, account or token.

    uv run python scripts/diagnostics/aqrc_snapshot_export.py --out ~/Downloads/aqrc_snapshot

Requires a working bridge forward (see docs/aqrc-cli-access.md). Output is
private source data: keep it out of Git.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aqrc_cli import request  # noqa: E402

EXCLUDED_SCHEMAS = {'admin'}          # membership/user tables: personal data, not science
EXCLUDED_TABLES = {'dbo.sysdiagrams'}
MAX_CHARS = 1_048_576


class Exporter:
    def __init__(self, database: str, out: Path):
        self.database, self.out = database, out
        self.queries = (out / 'queries.jsonl').open('a', encoding='utf-8')

    def query(self, sql: str, *, limit: int = 10_000, timeout: int = 120, label: str = '') -> dict:
        self.queries.write(json.dumps({'label': label, 'database': self.database, 'sql': sql}) + '\n')
        result = request('query', database=self.database, sql=sql, parameters={},
                         limit=limit, max_chars=MAX_CHARS, timeout=timeout)
        if not result.get('ok'):
            raise RuntimeError(f'{label}: bridge error {result.get("error")} {result.get("sqlErrorNumber")}')
        if result.get('truncatedCellCount'):
            raise RuntimeError(f'{label}: {result["truncatedCellCount"]} truncated cells')
        return result


def quote(name: str) -> str:
    return '[' + name.replace(']', ']]') + ']'


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(columns)
        for r in rows:
            w.writerow(['' if r.get(c) is None else r[c] for c in columns])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def export(database: str, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    ex = Exporter(database, out)
    started = dt.datetime.now(dt.timezone.utc).isoformat()

    schema = ex.query("""SELECT c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION, c.COLUMN_NAME, c.DATA_TYPE,
        c.CHARACTER_MAXIMUM_LENGTH, c.NUMERIC_PRECISION, c.NUMERIC_SCALE, c.IS_NULLABLE
        FROM INFORMATION_SCHEMA.COLUMNS c JOIN INFORMATION_SCHEMA.TABLES t
          ON t.TABLE_SCHEMA = c.TABLE_SCHEMA AND t.TABLE_NAME = c.TABLE_NAME
        WHERE t.TABLE_TYPE = 'BASE TABLE'
        ORDER BY c.TABLE_SCHEMA, c.TABLE_NAME, c.ORDINAL_POSITION""", label='schema')
    if schema['hasMore']:
        raise RuntimeError('schema listing exceeded one page')
    write_csv(out / '_schema_columns.csv', schema['columns'], schema['rows'])
    keys = ex.query("""SELECT k.TABLE_SCHEMA, k.TABLE_NAME, k.COLUMN_NAME, k.ORDINAL_POSITION
        FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS tc JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE k
          ON k.CONSTRAINT_NAME = tc.CONSTRAINT_NAME AND k.TABLE_SCHEMA = tc.TABLE_SCHEMA
        WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'
        ORDER BY k.TABLE_SCHEMA, k.TABLE_NAME, k.ORDINAL_POSITION""", label='primary_keys')
    write_csv(out / '_schema_primary_keys.csv', keys['columns'], keys['rows'])

    tables: dict[str, list[dict]] = {}
    for c in schema['rows']:
        tables.setdefault(f"{c['TABLE_SCHEMA']}.{c['TABLE_NAME']}", []).append(c)
    pk: dict[str, list[str]] = {}
    for k in keys['rows']:
        pk.setdefault(f"{k['TABLE_SCHEMA']}.{k['TABLE_NAME']}", []).append(k['COLUMN_NAME'])

    report = []
    for name, cols in sorted(tables.items()):
        sch, tab = name.split('.', 1)
        if sch in EXCLUDED_SCHEMAS or name in EXCLUDED_TABLES:
            report.append({'table': name, 'status': 'excluded', 'rows': '', 'file': ''})
            continue
        colnames = [c['COLUMN_NAME'] for c in cols]
        has_blob = any(c['DATA_TYPE'] in ('varbinary', 'binary', 'image') or c['CHARACTER_MAXIMUM_LENGTH'] == '-1'
                       for c in cols)
        order = pk.get(name) or [c['COLUMN_NAME'] for c in cols
                                 if c['DATA_TYPE'] not in ('varbinary', 'binary', 'image', 'text', 'ntext', 'xml')]
        fq = f'{quote(sch)}.{quote(tab)}'
        expected = int(ex.query(f'SELECT COUNT_BIG(*) AS N FROM {fq}', label=f'count {name}')['rows'][0]['N'])
        page = 400 if has_blob else 10_000
        rows: list[dict] = []
        offset = 0
        while offset < expected or (offset == 0 and expected == 0):
            if expected == 0:
                break
            sql = (f"SELECT {', '.join(quote(c) for c in colnames)} FROM {fq} "
                   f"ORDER BY {', '.join(quote(c) for c in order)} "
                   f"OFFSET {offset} ROWS FETCH NEXT {page} ROWS ONLY")
            r = ex.query(sql, limit=page, label=f'page {name} @{offset}')
            if r.get('byteBudgetReached'):
                if page == 1:
                    raise RuntimeError(f'{name}: single row exceeds the response budget')
                page = max(1, page // 2)
                continue
            if r['columns'] != colnames:
                raise RuntimeError(f'{name}: column list changed')
            rows.extend(r['rows'])
            offset += len(r['rows'])
            if not r['rows']:
                break
        if len(rows) != expected:
            raise RuntimeError(f'{name}: exported {len(rows)} rows, COUNT_BIG {expected}')
        if pk.get(name):
            ids = {tuple(x[c] for c in pk[name]) for x in rows}
            if len(ids) != len(rows):
                raise RuntimeError(f'{name}: duplicate primary keys across pages')
        fname = f'{sch}.{tab}.csv'
        write_csv(out / fname, colnames, rows)
        report.append({'table': name, 'status': 'ok', 'rows': expected, 'file': fname})
        print(f'{name}: {expected} rows', flush=True)

    ex.queries.close()
    with (out / '_tables.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['table', 'status', 'rows', 'file'])
        w.writeheader()
        w.writerows(report)
    receipt = {'database': database, 'started_utc': started,
               'finished_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'tables_exported': sum(r['status'] == 'ok' for r in report),
               'tables_excluded': [r['table'] for r in report if r['status'] == 'excluded'],
               'conventions': 'NULL as empty string; binary as base64; values as bridge text; primary-key order'}
    (out / '_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    manifest = []
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != '_manifest.csv':
            manifest.append({'file': p.name, 'bytes': p.stat().st_size, 'sha256': sha256(p)})
    with (out / '_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'bytes', 'sha256'])
        w.writeheader()
        w.writerows(manifest)
    return receipt


def zip_and_verify(folder: Path) -> Path:
    archive = folder.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            z.write(p, arcname=f'{folder.name}/{p.name}')
    with zipfile.ZipFile(archive) as z:
        for p in sorted(folder.iterdir()):
            h = hashlib.sha256()
            with z.open(f'{folder.name}/{p.name}') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            if h.hexdigest() != sha256(p):
                raise RuntimeError(f'zip entry mismatch: {p.name}')
    (archive.parent / (archive.name + '.sha256.txt')).write_text(f'{sha256(archive)}  {archive.name}\n')
    return archive


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--database', default='Networks_1_0')
    ap.add_argument('--out', type=Path, required=True, help='new folder (must not exist)')
    ap.add_argument('--zip', action='store_true', help='also write a verified ZIP and checksum beside it')
    a = ap.parse_args()
    receipt = export(a.database, a.out.expanduser())
    print(json.dumps(receipt, indent=2))
    if a.zip:
        print('zip:', zip_and_verify(a.out.expanduser()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
