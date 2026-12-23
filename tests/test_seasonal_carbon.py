"""Numerical and cohort checks for the Dec 11 Addis gallery page."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery/data"))
import export_meeting_20261211_carbon as page

sc = page.sc


@pytest.fixture(scope="module")
def cohorts():
    return page.cohorts()


def test_id_and_date_both_matter():
    left = pd.DataFrame({"id": ["ETAD-0001"], "date": pd.to_datetime(["2023-01-04"])})
    right = left.assign(id="ETAD-0001-2")
    assert sc.join_dates(left, right).id.tolist() == ["ETAD-0001"]
    with pytest.raises(ValueError, match="dates disagree"):
        sc.join_dates(left, right.assign(date="2023-01-05"))
    with pytest.raises(pd.errors.MergeError):
        sc.join_dates(left, pd.concat([right, left]))


def test_populations_and_normalization(cohorts):
    _, _, site, pairs, old, names = cohorts
    assert (len(site), len(pairs), len(old)) == (247, 246, 102)
    assert set(site.id) - set(pairs.id) == {"ETAD-0246"}
    assert pairs["HIPS Fabs"].count() == 232
    assert pairs.Season.value_counts().to_dict() == {"Bega": 87, "Belg": 89, "Kiremt": 70}
    assert (pairs.loc[pairs.date.dt.month.eq(2), "Season"] == "Belg").all()
    assert pairs.loc[pairs.period.eq("2024 Bega"), "date"].dt.year.nunique() == 2
    assert pairs[sc.MET].notna().all().all()
    assert len(pairs.dropna(subset=[m + " station" for m in sc.MET[1:]])) == 188
    np.testing.assert_allclose(old[names].sum(axis=1), 1, atol=3e-6)
    np.testing.assert_allclose(pairs["EC share"] + pairs["OC share"], pairs["TC share"])
    levels = page.overview(pairs).set_index("Season")
    np.testing.assert_allclose(
        levels.loc[["Bega", "Kiremt"], "TC share"], [0.424658, 0.563902], atol=1e-6
    )


def test_rank_controls_and_month_omission(cohorts):
    _, _, _, pairs, old, _ = cohorts
    x, y = ["Charcoal"], ["EC share", "OC share"]
    assert sc.rank_matrix(old, x, y, sc.POOLED)[0, 0] == pytest.approx(
        spearmanr(old.Charcoal, old["EC share"]).statistic
    )
    # Independent month centering includes ties and one-observation months.
    ranks = pairs[["Humidity", "OC share"]].rank()
    centered = ranks - ranks.groupby(pairs.ym).transform("mean")
    expected = centered.corr().iloc[0, 1]
    assert sc.rank_matrix(pairs, ["Humidity"], ["OC share"], sc.MONTH)[0, 0] == pytest.approx(
        expected
    )
    result = sc.links(old, x, y, [sc.ADJUSTED, sc.MONTH_MET], sensitivity=True)
    assert set(result.months) == {12}
    np.testing.assert_allclose(result.rho, [0.3668, 0.4595, 0.3027, 0.4152], atol=0.0006)
    assert (result.lo > 0).all() and (result.lo < result.hi).all()
    with pytest.raises(ValueError, match="complete"):
        sc.rank_matrix(old.assign(Charcoal=np.nan), x, y, sc.POOLED)


def test_public_bundle_is_current_and_has_no_spectral_factors():
    bundle = page.read("meetings/" + page.ID)
    tables = page.public_tables()
    assert set(tables) == set(bundle["tables"])
    for key, frame in tables.items():
        assert (
            page.columns(frame, 5 if key in {"points", "source_points"} else 4)
            == bundle["tables"][key]
        ), key
    assert "Factor 1" not in str(bundle)
    assert "etad246_huber" not in str(bundle)
    assert tables["ranks"].groupby("scenario").n.sum().eq(3726).all()
    volume = tables["volume"].loc[
        lambda t: t.ceiling.str.contains("central") & t.Season.eq("Kiremt")
    ]
    assert volume.set_index("volume").loc[["1.8 m³", "3.6 m³"], "pass_n"].tolist() == [33, 2]
    assert tables["calibration"].addis_n.eq(233).all()
    assert (
        tables["seasonal_weather"]
        .groupby(["calendar", "mode", "outcome", "variable"])
        .n.sum()
        .eq(246)
        .all()
    )


def test_private_cohort_is_a_partition_of_one_fit(cohorts):
    _, _, _, pairs, old, _ = cohorts
    joined, names = sc.spectral_overlap(pairs, page.read("research/python_pmf/python_pmf"))
    assert set(pairs.id) - set(joined.id) == {"ETAD-0158"}
    assert joined.id.isin(old.id).sum() == len(old)
    assert names == [f"Factor {i}" for i in range(1, 6)]
    links = page.private_tables()
    assert links.groupby("cohort").n.first().to_dict() == {
        "All matched": 245,
        "Historical overlap": 102,
        "Additional filters": 143,
    }
    assert set(links.variable) == set(names)
    assert links.rho.between(-1, 1).all()
