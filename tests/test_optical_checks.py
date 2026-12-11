"""Independent checks of the reported filter matches, deletions and scenario thresholds."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery/data"))
import export_meeting_20261211_checks as page
from meeting_bundle import columns

oc = page.oc


@pytest.fixture(scope="module")
def tables():
    # The experimental comparison ships in the public release archive. A source-only
    # checkout still has all original measurements in the new figure. Extract ONLY
    # those input columns and rerun every prediction and regression from scratch.
    base = page.base
    key = "experimental/hips_ceiling_evidence"
    read = base.read
    pairs = pd.DataFrame(read("meetings/" + page.ID)["tables"]["errors"])
    pairs = pairs.loc[pairs.model.eq("2.26"), ["id", "tau", "observed"]].rename(
        columns={"observed": "x"}
    )
    assert len(pairs) == pairs.id.nunique() == 293
    sites = [
        {"code": code, "points": pairs[pairs.id.str.startswith(code + "-")].to_dict("records")}
        for code in oc.SITE_NAMES
    ]
    if (base.DATA / (key + ".json")).is_file():
        # Reconcile every observed value against the separate archive when available.
        original = read(key)["aeth"]
        assert {s["code"]: s["points"] for s in sites} == {s["code"]: s["points"] for s in original}
        return page.build()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base, "read", lambda name: {"aeth": sites} if name == key else read(name))
        return page.build()


def test_fold_excludes_every_member_of_same_month():
    depth = np.array([1, 1, 1, 1], float)
    load = np.array([15, 90, 2, 8], float)
    months = ["a", "a", "b", "c"]
    e = oc.held_errors(depth, load, months)
    np.testing.assert_allclose(load[:2] * np.exp(e[:2]), [4, 4])
    load[1] = 0.1
    assert oc.held_errors(depth, load, months)[0] == pytest.approx(e[0])
    with pytest.raises(ValueError):
        oc.held_errors(depth, load, ["a"] * 4)
    with pytest.raises(ValueError):
        oc.held_errors(oc.rc.linearise([1, 2, 3, 4], 2), load, months)
    assert oc.score(np.log([2, 0.5]))["typical"] == pytest.approx(1)


def test_predictions_and_coverage(tables):
    depth = np.array([0.02, 0.95, 1.51])
    np.testing.assert_allclose(page.white.two_zone(page.white_inverse(depth), 10), depth)
    scores = tables["scores"].set_index(["city", "model"])
    assert scores.loc[("Addis", "2.26"), "wins"] == 18
    assert scores.loc[("Addis", "2.26"), "typical"] == pytest.approx(0.108, abs=0.0006)
    for model, data in tables["errors"].groupby("model"):
        assert len(data) == data.id.nunique() == 293
        bands = tables["support"].query("model==@model")
        assert bands.n.sum() == 293 and bands.n.eq(0).equals(bands.gain.isna())
        assert bands.loc[bands.band.eq("0.30 to <0.35"), "n"].sum() == 6
        for city, d in data.groupby("city"):
            q = np.abs(np.log(d.predicted / d.observed))
            assert np.expm1(np.median(q)) == pytest.approx(scores.loc[(city, model), "typical"])
            assert len(d) == scores.loc[(city, model), "filters"]
            np.testing.assert_allclose(d.error, 100 * (d.predicted / d.observed - 1))


def test_residual_plots_and_correlations_share_one_population(tables):
    t = tables["tracers"]
    assert t.n.eq(88).all() and t.months.eq(12).all()
    raw = tables["pmf_points"]
    bc = t.query("factor=='Charcoal' and metric=='Aeth BC'").set_index("mode")
    assert bc.at["Pooled", "rho"] == pytest.approx(
        spearmanr(raw.Charcoal, raw["Aeth BC"]).statistic
    )
    assert bc.at["Month + weather", "low"] > 0.48
    assert bc.at["Add PM₂.₅", "rho"] == pytest.approx(0.4542, abs=0.0001)
    for mode, d in tables["adjusted"].groupby("mode"):
        assert set(d.id) == set(raw.id) and len(d) == len(raw)
        assert d.charcoal.corr(d.bc) == pytest.approx(bc.at[mode, "rho"])
        if mode != "Pooled":
            np.testing.assert_allclose(
                d.groupby(d.date.str[:7])[["charcoal", "bc"]].sum(), 0, atol=1e-8
            )
    assert tables["within"].n.eq(166).all()


def test_network_omission_excludes_site_in_both_models(tables):
    d = tables["site_points"].query("measure=='Sulfate' and group=='< 0.60'").set_index("code")
    assert len(d) == 12
    pred = tables["predicted"].query("measure=='Sulfate'").set_index("code")
    for site in d.index:
        others = d.drop(site)
        slope = others.share.cov(others.gap) / others.share.var()
        assert pred.at[site, "baseline"] == pytest.approx(others.gap.mean())
        assert pred.at[site, "predicted"] == pytest.approx(
            others.gap.mean() + slope * (d.at[site, "share"] - others.share.mean())
        )
    cell = tables["site_checks"].query("measure=='Sulfate' and group=='< 0.60'").iloc[0]
    assert cell.baseline - cell.mae == pytest.approx(pred.gain.mean())
    assert cell.wins == 9
    assert cell.adjusted == pytest.approx(0.847, abs=0.001)


def test_volume_caps_reach_requested_coverage_and_next_hundredth_of_a_cubic_metre_fails(tables):
    site = page.base.cohorts()[2]
    for row in tables["limits"].itertuples():
        d = site if row.Season == "All" else site[site.Season == row.Season]
        top = oc.TOPS[row.ceiling]

        def passes(volume):
            x = volume / d.volume * d.tau / (1 - d.tau / top)
            return (x / (top + x) <= 0.20).sum()

        assert passes(1.8) == row.pass18 and passes(3.6) == row.pass36
        required = np.ceil(int(row.target[:-1]) * row.n / 100)
        assert passes(row.cap) >= required > passes(row.cap + 0.01)


def test_export_round_trips_without_private_inputs(tables):
    published = page.base.read("meetings/" + page.ID)
    assert page.narrative(tables) == published["text"]
    assert set(tables) == set(published["tables"])
    for name, frame in tables.items():
        expected = pd.DataFrame(published["tables"][name])
        actual = pd.DataFrame(columns(frame, 8))
        pd.testing.assert_frame_equal(actual, expected, atol=1e-8)
