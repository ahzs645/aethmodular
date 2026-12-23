"""Build the loading, composition and tracer checks from public gallery data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import export_meeting_20261211_carbon as base
import export_hips_warren as white
import optical_checks as oc
from meeting_bundle import write_bundle

ID = "optical-checks-20261211"


def evidence():
    """The paired aethalometer loadings: the ceiling-evidence export, else the same points as this page saved them.

    That export is not committed. ``errors`` in this page's own file carries its id, depth and loading
    unrounded, so a source checkout can rebuild everything here, the measurements unchanged.
    """
    key = "experimental/hips_ceiling_evidence"
    if (base.DATA / f"{key}.json").is_file():
        return base.read(key)
    points = pd.DataFrame(base.read(f"meetings/{ID}")["tables"]["errors"]).query("model == '2.26'")
    points = points[["id", "tau", "observed"]].rename(columns={"observed": "x"})
    return {"aeth": [{"code": code, "points": points[points.id.str.startswith(code + "-")].to_dict("records")}
                     for code in oc.SITE_NAMES]}


def white_inverse(depth):
    """Numerically invert the gallery's two-zone model on the observed range."""
    return np.array([brentq(lambda x: white.two_zone(x, 10) - tau, 0, 10 * tau) for tau in depth])


def build():
    full, _, site, pairs, pmf, names = base.cohorts()
    ref = base.read("spartan_reference")
    aeth = oc.aeth_points(evidence(), full)
    tables = oc.optical_tables(aeth, white_inverse)
    tables.update(oc.tracer_tables(ref, aeth, pairs, pmf, names))
    tables.update(oc.network_tables(ref, full, base.read("hips_linearise/linearise")))
    tables.update(oc.volume_tables(site))
    return tables


def narrative(t):
    scores = t["scores"].set_index(["city", "model"])
    addis = scores.loc["Addis"]
    central = addis.loc["2.26"]
    site = t["site_checks"].set_index(["group", "measure"])
    sulfate = site.loc[("< 0.60", "Sulfate")]
    sulfur = site.loc[("< 0.60", "Sulfur")]
    within = t["within"].set_index(["mode", "metric"])
    local = within.loc["Add weather"]
    c = t["tracers"].query("factor == 'Charcoal'").set_index(["mode", "metric"])
    bc = c.xs("Aeth BC", level="metric")
    k = c.loc[("Month + weather", "Ionic K")]
    fossil = t["tracers"].query("factor == 'Fossil fuel' and metric == 'Sulfate'").set_index("mode")
    thin = t["support"].query("model == '2.26' and band == '0.30 to <0.35'").n.sum()
    replay = t["limits"].query("target == '80%' and ceiling == '2.26'").set_index("Season")
    wet = replay.loc["Kiremt"]
    return {
        "intro": f"Can we use HIPS optical depth to predict an independent optical measurement on a new filter? "
        f"We tested **{int(scores.loc[(slice(None), oc.LINEAR), 'filters'].sum())} paired filters** at four sites. "
        "The correction helps most in Addis Ababa. The chemistry and source comparisons below test possible explanations, "
        "and the volume replay shows where a field experiment would be most informative.",
        "optics": f"On {central.filters:.0f} Addis filters the typical multiplicative gap falls from "
        f"**{addis.loc[oc.LINEAR, 'typical']:.1%} to {central.typical:.1%}** with the 2.26 ceiling. "
        f"It improves mean absolute log error in **{central.wins:.0f} of {central.months:.0f} months**. "
        f"The 1.90 scenario gives {addis.loc['1.90', 'typical']:.1%}. Fitting a curve to optical depth and predicting loading from depth ask different questions.",
        "support": "All paired Addis filters lie above 0.45 and all Pasadena pairs below 0.30. "
        f"Only {thin} pairs fall between 0.30 and 0.35, all in Delhi or Beijing. A site contrast alone cannot identify the depth where a correction becomes useful.",
        "network": f"Among {sulfate.n:.0f} sites with more precise response exponents, the rank correlations with the exponent gap are "
        f"**{sulfur.rho:.2f} for XRF sulfur** and **{sulfate.rho:.2f} for sulfate ion**. "
        f"Using sulfate reduces mean absolute error from {sulfate.baseline:.3f} to {sulfate.mae:.3f} when predicting each omitted site. "
        "A positive gap means less bending than the loading model predicts.",
        "local": f"Across **{local.iloc[0].n:.0f} Addis filters**, after accounting for month, aethalometer loading and weather, "
        f"the correlation with HIPS depth is {local.loc['Sulfate share', 'rho']:.2f} for sulfate share and "
        f"{local.loc['Sulfate', 'rho']:.2f} for sulfate concentration. Iron reaches {local.loc['Iron', 'rho']:.2f}, "
        f"then falls to {within.loc[('Add weather, PM₂.₅ and volume', 'Iron'), 'rho']:.2f} with mass and volume controls. "
        "This tests individual depths within Addis. The site comparison above tests differences in fitted slopes.",
        "tracers": f"On **{k.n:.0f} matched 2023 filters**, the historical PMF charcoal share tracks aethalometer BC "
        f"(ρ = {bc.loc['Pooled', 'rho']:.2f} pooled, {bc.loc['Month + weather', 'rho']:.2f} after month and weather, "
        f"{bc.loc['Add PM₂.₅', 'rho']:.2f} after also adjusting for PM₂.₅). "
        f"Ionic potassium tracks it too (ρ = {k.rho:.2f} after month and weather). These independent measurements support a combustion association. "
        "Neither identifies charcoal uniquely. "
        f"The strongest sulfate link is with the historical **fossil fuel** factor (ρ = {fossil.loc['Month + weather', 'rho']:.2f} after month and weather, "
        f"{fossil.loc['Add PM₂.₅', 'rho']:.2f} with PM₂.₅ too). Secondary sulfate can co-vary with this factor without coming from a single source.",
        "volume": f"At the central ceiling, reducing volume from 3.6 to 1.8 m³ brings **{wet.pass18:.0f} of {wet.n:.0f} Kiremt filters** "
        f"inside the 20% loss limit, up from {wet.pass36:.0f}. Reaching 80% in this season would take about {wet.cap:.2f} m³ or less. "
        "Sampling less air also reduces collected mass. Test several volumes side by side and check detection limits before changing operations.",
    }


def main():
    tables = build()
    write_bundle(
        ID,
        generated_from="SPARTAN filter chemistry, HIPS and paired aethalometer data, ERA5 and historical PMF",
        colors=base.sc.SEASONS,
        tables=tables,
        text=narrative(tables),
        digits={name: 8 for name in tables},
    )


if __name__ == "__main__":
    main()
