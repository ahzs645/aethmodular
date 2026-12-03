"""Expected AIRSpec baselines for the browser port's parity test (gallery/app/src/lib/airspec).

The spectra are synthetic, so the fixture can be committed: a sloping continuum, a broad O-H hump,
C-H, carbonyl and nitrate-like bands, the two PTFE peaks and a small ripple, on grids the network
actually uses. airspec.test.mjs rebuilds the same spectra from SPECTRA below and compares its result
with the vendored Python port (src/pmf/vendor/airspec_baseline.py), DF1 = 6 and DF2 = 4 as in the
network baselines.

    uv run python gallery/data/airspec_parity_fixture.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/pmf/vendor"))
from airspec_baseline import airspec_baseline_matrix  # noqa: E402

OUT = ROOT / "gallery/app/src/lib/airspec/airspec_fixture.json"
# grids from the network shards (first, last, n), and per-spectrum band heights
SPECTRA = [
    {"grid": [3997.791217327118, 418.8704981803894, 2513], "slope": 3.0e-5, "oh": 0.030, "ch": 0.020, "co": 0.015, "no3": 0.010, "ptfe": 0.40},
    {"grid": [3997.8789355527347, 419.2478626044922, 2502], "slope": 1.2e-5, "oh": 0.060, "ch": 0.008, "co": 0.030, "no3": 0.025, "ptfe": 0.55},
    {"grid": [3997.8040616491703, 418.48696641479495, 1857], "slope": 5.0e-5, "oh": 0.010, "ch": 0.035, "co": 0.005, "no3": 0.002, "ptfe": 0.30},
]
EVERY = 4   # expected values are kept at every 4th grid point, enough to check the whole curve


def gauss(wn, centre, width):
    return math.exp(-(((wn - centre) / width) ** 2))


def spectrum(spec):
    """Mirrored exactly in airspec.test.mjs: plain arithmetic, exp and sin per point."""
    first, last, n = spec["grid"]
    wn = [first + (last - first) * i / (n - 1) for i in range(n)]
    y = [0.05 + spec["slope"] * (w - 400) + spec["oh"] * gauss(w, 3300, 220) + spec["ch"] * gauss(w, 2920, 35)
         + spec["co"] * gauss(w, 1720, 30) + spec["no3"] * gauss(w, 1340, 40) + spec["ptfe"] * gauss(w, 1210, 18)
         + 0.85 * spec["ptfe"] * gauss(w, 1150, 16) + 1e-4 * math.sin(w / 7) for w in wn]
    return np.array(wn), np.array(y)


def main():
    out = []
    for spec in SPECTRA:
        wn, y = spectrum(spec)
        base, _ = airspec_baseline_matrix(wn, y[None])
        b = base[0]
        ok = np.isfinite(b)
        start, end = int(np.argmax(ok)), int(len(ok) - np.argmax(ok[::-1]))
        out.append({**spec, "start": start, "end": end, "every": EVERY,
                    "baseline": [float(v) for v in b[start:end:EVERY]]})
    OUT.write_text(json.dumps({"source": "gallery/data/airspec_parity_fixture.py", "df1": 6, "df2": 4, "spectra": out}) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
