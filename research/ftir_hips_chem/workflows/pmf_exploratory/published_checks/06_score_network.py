"""Score every prepared site with the published Addis factors and list how well they fit each site.

Writes network_scores.csv (per filter: private). A good fit elsewhere is spectral similarity, not a source.
"""

from concurrent.futures import ProcessPoolExecutor

from checks_common import *

M = np.load(out() / "model_v1.npz")
F, K, wn, se = (M[n] for n in ("F", "K", "wn", "se"))
Fw = (F / se).T


def spectra(site):
    """A site's scans on the model's wavenumbers, and which of those its instrument covers."""
    ids, w, y, inventory = load(site)
    covered = (wn >= w[0]) & (wn <= w[-1])
    return ids, np.stack([np.interp(wn, w, c) for c in y]), covered, inventory


def score(site):
    ids, X, m, inventory = spectra(site)
    at = {k: i for i, k in enumerate(ids)}
    inventory = inventory[inventory.status.isin(["eligible", "blank"]) & inventory.index.isin(ids)]
    records = []
    for r in inventory.itertuples():
        x = X[at[r.Index]]
        g = rows(Fw[m], (x / se)[m][None])[0]
        rel = np.sqrt((((x - g @ F)[m]) ** 2).sum() / (x[m] ** 2).sum())
        records.append(dict(site=site, filter_id=r.Index, status=r.status, date=r.date, lot=r.lot, rel=rel,
                            negative=-np.minimum(x[m], 0).sum() / np.abs(x[m]).sum(), om_ug=g @ K,
                            **{f"K{i + 1}": g[i] * K[i] / (r.volume_m3 or np.nan) for i in range(5)}))  # fmt: skip
    return pd.DataFrame(records)


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        a = pd.concat(pool.map(score, sites()))
    shares = [f"K{i}" for i in range(1, 6)]
    a["OM"] = a[shares].sum(axis=1, min_count=5)
    a.to_csv(out() / "network_scores.csv", index=False)
    e = a[a.status == "eligible"]
    published = set(np.load(out() / "recovered_F.npz")["ids"]) - {FLAT}
    limit = e[e.filter_id.isin(published)].rel.quantile(0.95)
    print("published filters: relative residual median %.3f, 95th percentile %.3f"
          % (e[e.filter_id.isin(published)].rel.median(), limit))  # fmt: skip
    q = e.groupby("site").agg(n=("rel", "size"), residual=("rel", "median"),
                              within=("rel", lambda v: (v <= limit).mean()), negative=("negative", "median"))  # fmt: skip
    total = e.groupby("site")[shares].sum()
    total = total.div(total.sum(axis=1), axis=0).set_axis(NAMES, axis=1)
    print(q.round(3).join(total.round(2)).sort_values("residual").to_string())
