"""Prepare every site's native scans with the repository's published settings (src/pmf/prepare.py).

    01_prepare_sites.py RAW_DIR

RAW_DIR holds <SITE>_filters.csv, <SITE>_analysis.csv and <SITE>_scans.csv, the laboratory's native FTIR
tables. Sites already prepared are left alone.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from checks_common import WORKERS, private

from src.pmf.prepare import prepare_native


def prepare(job):
    raw, site = job
    try:
        r = prepare_native(
            *(raw / f"{site}_{t}.csv" for t in ("filters", "analysis", "scans")), private() / "prep" / site, site=site
        )
        return site, r["physical_filters"], r["counts"], r["processed_scans"], r["model_features"]
    except Exception as error:  # noqa: BLE001 - one site's bad table should not stop the others
        return site, "failed", repr(error)[:200]


if __name__ == "__main__":
    raw = Path(sys.argv[1]).expanduser()
    (private() / "prep").mkdir(parents=True, exist_ok=True)
    todo = sorted({p.name.split("_")[0] for p in raw.glob("*_scans.csv")})
    todo = [(raw, s) for s in todo if not (private() / "prep" / s).exists()]
    with ProcessPoolExecutor(WORKERS) as pool:
        for result in pool.map(prepare, todo):
            print(*result, flush=True)
