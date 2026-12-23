import sys
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


SCRIPTS = Path(__file__).resolve().parents[1] / "research/ftir_hips_chem/scripts"
sys.path.insert(0, str(SCRIPTS))

import etad_factors  # noqa: E402
from etad_factors import (  # noqa: E402
    FRACTION_COLUMNS,
    add_dominant_source,
    attach_factors_by_date,
    normalize_gf_fractions,
    source_shares,
)


def _factors():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-04"]),
        "GF1 (Sea Salt Mixed)": [0.01, 0.05],
        "GF2 (Wood Burning)": [0.02, 0.10],
        "GF3 (Charcoal)": [0.03, 0.20],
        "GF4 (Polluted Marine)": [0.04, 0.05],
        "GF5 (Fossil Fuel Combustion)": [0.10, 0.10],
        # organic matter: another dominant source than GF on the first day
        "K_F1 Sea Salt Mixed (ug/m3)": [0.5, 0.5],
        "K_F2 Wood Burning (ug/m3)": [1.0, 2.0],
        "K_F3 Charcoal (ug/m3)": [2.0, 4.0],
        "K_F4 Polluted Marine (ug/m3)": [0.5, 0.5],
        "K_F5 Fossil Fuel Combustion (ug/m3)": [1.0, 1.0],
    })


def test_attaches_to_tz_aware_datetime_index():
    frame = pd.DataFrame(
        {"bc": [1.0, 2.0]},
        index=pd.DatetimeIndex(
            ["2024-01-02 09:00", "2024-01-03 09:00"],
            tz="Africa/Addis_Ababa",
            name="sample_time",
        ),
    )

    result = attach_factors_by_date(frame, factors=_factors())

    assert result.loc[frame.index[0], "fossil_fuel_frac"] == pytest.approx(0.2)
    assert pd.isna(result.loc[frame.index[1], "fossil_fuel_frac"])
    assert result.index.equals(frame.index)


def test_attaches_to_tz_naive_datetime_index_without_localize_crash():
    frame = pd.DataFrame(
        {"bc": [1.0]},
        index=pd.DatetimeIndex(["2024-01-02 09:00"], name="sample_time"),
    )

    result = attach_factors_by_date(frame, factors=_factors())

    assert result["charcoal_frac"].iloc[0] == pytest.approx(0.4)


def test_shares_of_organic_matter_and_dominant_columns_are_added():
    frame = pd.DataFrame(
        {"bc": [1.0]},
        index=pd.DatetimeIndex(["2024-01-02 12:00"]),
    )

    result = attach_factors_by_date(frame, factors=_factors())

    assert result[FRACTION_COLUMNS].sum(axis=1).iloc[0] == pytest.approx(1.0)
    assert result[FRACTION_COLUMNS].dtypes.eq("float64").all()
    assert result["dominant_source"].iloc[0] == "charcoal"
    assert result["dominant_fraction"].iloc[0] == pytest.approx(0.4)


def test_caller_frame_is_not_mutated():
    frame = pd.DataFrame(
        {"bc": [1.0]},
        index=pd.DatetimeIndex(["2024-01-02 09:00"], tz="UTC"),
    )
    original = frame.copy(deep=True)

    result = attach_factors_by_date(frame, factors=_factors())

    assert result is not frame
    assert_frame_equal(frame, original)


def test_accepts_date_column_and_nearest_tolerance():
    frame = pd.DataFrame({
        "date": ["2024-01-03 18:00"],
        "bc": [1.0],
    })

    exact = attach_factors_by_date(frame, factors=_factors())
    nearest = attach_factors_by_date(
        frame,
        factors=_factors(),
        tolerance_days=1,
    )

    assert pd.isna(exact["dominant_source"].iloc[0])
    assert nearest["dominant_source"].iloc[0] == "charcoal"


def test_loads_factors_when_not_supplied(monkeypatch):
    frame = pd.DataFrame(
        {"bc": [1.0]},
        index=pd.DatetimeIndex(["2024-01-02"]),
    )
    calls = []

    def fake_loader():
        calls.append(True)
        return _factors()

    monkeypatch.setattr(
        etad_factors,
        "load_etad_factors_with_filter_ids",
        fake_loader,
    )

    result = attach_factors_by_date(frame)

    assert calls == [True]
    assert result["dominant_source"].iloc[0] == "charcoal"


def test_gf_amplitudes_are_an_explicit_option():
    frame = pd.DataFrame({"date": ["2024-01-02"]})

    result = attach_factors_by_date(frame, factors=_factors(), basis="GF")

    assert result["dominant_source"].iloc[0] == "fossil_fuel"
    assert result["dominant_fraction"].iloc[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        source_shares(_factors(), basis="mass")


def test_the_option_can_follow_the_default_on_one_frame():
    shares = source_shares(_factors())
    assert_frame_equal(source_shares(shares, basis="GF")[FRACTION_COLUMNS],
                       normalize_gf_fractions(_factors())[FRACTION_COLUMNS])


def test_a_filter_without_apportioned_mass_has_no_shares():
    factors = _factors()
    factors.loc[0, [c for c in factors if c.startswith("K_F")]] = 0.0
    result = add_dominant_source(source_shares(factors))
    assert result.loc[0, FRACTION_COLUMNS].isna().all()
    assert pd.isna(result["dominant_source"].iloc[0])


def test_pooled_contributions_are_the_published_shares():
    """Anwar et al. (Addis Ababa): shares of organic matter over the 102 filters, in the paper's factor order."""
    factors = etad_factors.load_etad_factor_contributions()
    mass = factors[[c for c in factors if c.startswith("K_F")]]
    assert len(mass) == 102
    pooled = 100 * mass.sum() / mass.to_numpy().sum()
    assert pooled.to_list() == pytest.approx([9, 25, 37, 12, 17], abs=1.5)
    # and the per-filter shares are the same columns over their row sum
    shares = add_dominant_source(source_shares(factors))
    assert shares[FRACTION_COLUMNS].to_numpy() == pytest.approx(
        mass.to_numpy() / mass.sum(axis=1).to_numpy()[:, None])
    amplitudes = add_dominant_source(source_shares(factors, basis="GF"))
    assert (shares["dominant_source"] != amplitudes["dominant_source"]).sum() == 40
