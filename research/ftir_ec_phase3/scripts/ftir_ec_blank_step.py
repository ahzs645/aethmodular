"""Does the FTIR EC of SPARTAN filters change with the date they were measured? Field blanks say yes, on one instrument.

    python ftir_ec_blank_step.py SNAPSHOT_DIR SCANS_DIR [SCANS_DIR ...]

SNAPSHOT_DIR  the unpacked laboratory database snapshot (ftir.Calibrations.csv, ftir.SampleAnalysis.csv, spartan.Filters.csv)
SCANS_DIR     folders of scan tables (Id, Data in base64, first and last frequency), one or more CSV files each

EC per filter (µg) = intercept + sum(b x absorbance), absorbance = -log10(sample / background) on the calibration's grid.
See docs/ftir-ec-step-2026-12-23.md.
"""
import argparse
import base64
from pathlib import Path

import numpy as np
import pandas as pd

SETS = {"251": 11, "253": 27}          # ftir.CalibrationSets, EC_ftir, accepted
STEP = pd.Timestamp("2025-11-08")      # between the last run before (24 Oct) and the first run after (24 Nov)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("scans", type=Path, nargs="+")
    a = ap.parse_args()

    def read(name, **k):
        return pd.read_csv(a.snapshot / f"{name}.csv", encoding="utf-8-sig", low_memory=False, **k)

    cal = {}
    for lot, i in SETS.items():
        d = read("ftir.Calibrations").query("CalibrationSetId == @i").sort_values("RowNumber")
        cal[lot] = float(d.b.iloc[0]), d.b.to_numpy()[1:]
        grid = d.Wavenumber.to_numpy()[1:]
    runs = read("ftir.SampleAnalysis", usecols=["MediaId", "InstrumentId", "AnalysisDate", "AnalysisQcCode", "SampleScanId",
                                               "BackgroundScanId"])
    f = read("spartan.Filters")
    b = f[f.ExternalFilterType == "FB"].merge(runs[runs.AnalysisQcCode == 1], on="MediaId")
    need, spectra = set(b.SampleScanId) | set(b.BackgroundScanId), {}
    for path in (p for folder in a.scans for p in sorted(folder.glob("*scans*.csv"))):
        s = pd.read_csv(path, encoding="utf-8-sig")
        for r in s[s.Id.isin(need)].itertuples():
            y = np.frombuffer(base64.b64decode(r.Data), "<f4").astype(float)
            w = np.linspace(r.FrequencyOfFirstPoint, r.FrequencyOfLastPoint, len(y))
            o = np.argsort(w)
            spectra[r.Id] = np.interp(grid, w[o], y[o])
    b = b[b.SampleScanId.isin(spectra) & b.BackgroundScanId.isin(spectra)].copy()
    b["measured"] = pd.to_datetime(b.AnalysisDate, format="mixed")
    b["lot"] = b.ExternalLotId.astype(str)
    for lot, (b0, v) in cal.items():
        b[f"EC, cal {lot}"] = [b0 - np.log10(spectra[i] / spectra[j]) @ v for i, j in zip(b.SampleScanId, b.BackgroundScanId)]
    cols = [f"EC, cal {lot}" for lot in cal]
    b = b[b.lot.isin(cal)]
    b["half-year"] = b.measured.dt.year.astype(str) + np.where(b.measured.dt.month < 7, " H1", " H2")
    b["period"] = np.where(b.measured < STEP, "before", "after")
    for keys in (["InstrumentId", "lot", "half-year"], ["InstrumentId", "lot", "period"]):
        g = b.groupby(keys)[cols]
        print(pd.concat([g.size().rename("n"), g.median().round(2)], axis=1).to_string(), "\n")
    d = b[(b.InstrumentId == 2) & (b.lot == "251") & (b.measured >= "2025-01-01")]
    x, y = (d.loc[d.period == p, "EC, cal 251"].to_numpy() for p in ("before", "after"))
    rng = np.random.default_rng(0)
    boot = [np.median(rng.choice(y, len(y))) - np.median(rng.choice(x, len(x))) for _ in range(4000)]
    print(f"Instrument 2, lot 251, 2025 on: {np.median(x):.2f} (n {len(x)}) to {np.median(y):.2f} (n {len(y)}) µg per filter, "
          f"step {np.median(y) - np.median(x):.2f} [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]")


if __name__ == "__main__":
    main()
