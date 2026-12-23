"""Compare the recovered factors and the archived shares with the figures of Anwar's published dissertation.

The factor spectra here are recovered from the archived contributions, so the printed spectra are an outside check.
Values read from the figures are in dissertation_values.json. Needs 02_recover_factors.py.
"""

import json
from pathlib import Path

from checks_common import *

published = json.loads((Path(__file__).parent / "dissertation_values.json").read_text())
recovered = np.load(out() / "recovered_F.npz")
wn, F = recovered["wn"], recovered["F"]


def cosine(points, spectrum):
    """Best cosine similarity over small shifts of the axis, which is only known to about one pixel."""
    x, y = np.array(points, float).T
    keep = (x >= 2500) | ((x <= 2300) & (x >= 1530))
    x, y = x[keep], y[keep]
    fits = [np.interp(x + s, wn, spectrum) for s in range(-10, 11)]
    return max(f @ y / np.linalg.norm(f) / np.linalg.norm(y) for f in fits)


print("cosine of each printed spectrum (row) with each recovered factor (column):", ", ".join(NAMES))
for name in NAMES:
    print(f"  {name:16}", " ".join(f"{cosine(published['spectra'][name], f):.3f}" for f in F))

archive = pd.read_csv(FILTERS / "ETAD Factor Contributions .csv", encoding="utf-8-sig")
day = pd.to_datetime(archive.oldDate, format="%m/%d/%Y").dt.strftime("%m-%d")
season = np.select([day < "02-26", day < "04-29", day < "10-01"], ["First Dry", "Less Rainy", "More Rainy"], "Second Dry")
mean = archive[KF].groupby(season).mean()
share = 100 * mean.div(mean.sum(axis=1), axis=0)
gap = share - pd.DataFrame(published["seasons"], index=KF).T
print("seasonal shares of organic matter from K_F (%)\n", share.set_axis(NAMES, axis=1).round(1).to_string())
print("largest difference from Fig. S2.11: %.1f percentage points" % gap.abs().max().max())
