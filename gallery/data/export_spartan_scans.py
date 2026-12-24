"""One file of raw FTIR scans per site, so the gallery can rebuild a site's PMF with one request.

    uv run --no-sync python gallery/data/export_spartan_scans.py

Copies the raw traces already published one file per filter by export_spartan_network.py, unchanged, down to 1420 cm-1
(the AIRSpec baseline reads 4000 to 1425 and the PMF model 4000 to 1520). It keeps the analyses the PMF can use:
laboratory QC code 1, no invalid point, PM2.5 or field blank. Everything else about a scan stays in the site's native file.

A pack is: the length of its JSON header (uint32, little endian), the header {analysis id: {offset, n, step}}, then the
traces in the coding of spectrum_codec.py. Offsets count from the end of the header. n is the points kept.
"""
from __future__ import annotations

import gzip
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_spartan_network import ROOT, json_bytes, write_asset  # noqa: E402

LOWEST = 1420.0


def usable(a):
    return a['qc'] == '1' and not a['invalid_points'] and bool(a.get('series')) and a['filter_type'] in ('PM2.5', 'FB')


def pack_site(native, read):
    """The pack of one site, or None without a usable scan. `read` returns the decompressed bytes of a spectrum file."""
    header, blocks, offset = {}, [], 0
    for entry in native['spectra'].values():
        analyses = [a for a in entry['analyses'] if usable(a)]
        body = read(entry['file']) if analyses else b''
        for a in analyses:
            trace = a['series']['raw']
            planes = np.frombuffer(body, np.uint8, 4 * trace['n'], trace['offset']).reshape(4, trace['n'])
            # Differences run from the first point, so a shorter trace is the same bytes with the tail of each plane cut.
            n = int((np.linspace(a['first'], a['last'], trace['n']) > LOWEST).sum())
            header[a['analysis_id']] = dict(offset=offset, n=n, step=trace['step'])
            blocks.append(planes[:, :n].tobytes())
            offset += 4 * n
    if not header:
        return None
    text = json_bytes(header)
    return struct.pack('<I', len(text)) + text + b''.join(blocks)


def main(data=ROOT / 'gallery/app/public/data'):
    index_path = data / 'spartan_network/index.json'
    index = json.loads(index_path.read_text())

    def read(path):
        return gzip.decompress((data / path).read_bytes())
    size, scans = 0, 0
    for site in index['sites']:
        native = json.loads(read(site['native']))
        body = pack_site(native, read)
        site.pop('scans', None)
        if body:
            site['scans'] = write_asset(data / 'spartan_network', f'scans/{site["code"]}', body, 'bin')
            size += (data / site['scans']).stat().st_size
            scans += sum(usable(a) for e in native['spectra'].values() for a in e['analyses'])
    named = {Path(s['scans']).name for s in index['sites'] if 'scans' in s}
    for old in (data / 'spartan_network/scans').glob('*.bin.gz'):
        if old.name not in named:
            old.unlink()
    temporary = index_path.with_suffix('.json.tmp')
    temporary.write_bytes(json_bytes(index))
    temporary.replace(index_path)
    print(f'{scans} scans at {len(named)} sites, {size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
