"""The marimo notebooks in research/ftir_hips_chem/marimo/ run headless and say what the pipeline says.

hips_equations.py draws the HIPS equations as a graph whose live values come from scripts/hips_loading.py and
reference_closure.py; these tests check those values, the relations the gallery writes between the equations (early
bend = thickness variance, the pixelation limit, the inverse of White's Eq. 15), and that the notebook's Addis fits
reproduce the gallery export. filter_pairplot.py is checked for its complete-row set and that a box selection and
Keep give the same rows as the equivalent pandas filter. Needs the opt-in group: `uv sync --group marimo`.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("marimo")
pytest.importorskip("wigglystuff")

REPO = Path(__file__).resolve().parents[1]
NB_DIR = REPO / "research" / "ftir_hips_chem" / "marimo"
LIN = json.loads((REPO / "gallery/app/public/data/hips_linearise/linearise.json").read_text())


def _run(name: str) -> dict:
    sys.path.insert(0, str(NB_DIR))
    try:
        module = importlib.import_module(name)
        _, defs = module.app.run()
    finally:
        sys.path.remove(str(NB_DIR))
    return defs


@pytest.fixture(scope="module")
def eq():
    return _run("hips_equations")


@pytest.fixture(scope="module")
def pp():
    return _run("filter_pairplot")


def test_reading_graph_matches_hips_loading(eq):
    import hips_loading as hl
    import reference_closure as rc

    dag = eq["reading"]
    v, o = dag.values, dag.outputs
    tau = float(hl.optical_depth(v["fabs"], v["vol"], v["area"]))
    assert o["tau"] == pytest.approx(tau)
    assert o["u"] == pytest.approx(tau / v["tinf"])
    assert o["k"] == pytest.approx(float(hl.factor(tau, v["tinf"])))
    assert o["tlin"] == pytest.approx(o["k"] * o["tau"])          # tau_lin = k tau, as written in the graph
    assert o["tlin"] == pytest.approx(float(rc.linearise(tau, v["tinf"])))
    assert o["bclin"] == pytest.approx(o["k"] * v["fabs"] / v["mac"])
    # the worked example is the first Addis filter, read at the export's MAC: its BC is the exported HIPS BC
    assert o["bc"] == pytest.approx(LIN["filters"][0]["hips_bc"], abs=0.01)
    assert v["tinf"] == hl.IMPROVE_CEILING.central


def test_reading_graph_edges_are_the_written_dependencies(eq):
    edges = set(eq["reading"].edges)
    assert {("tau", "u"), ("tau", "k"), ("k", "tlin"), ("k", "bclin"), ("bc", "bclin"),
            ("w", "xw"), ("xw", "kw"), ("kw", "bcw")} <= edges
    assert eq["reading"].downstream("tau") == {"u", "k", "tlin", "bclin", "xw", "kw", "bcw"}


def test_dragging_a_number_recomputes_downstream(eq):
    dag = eq["reading"]
    before = dict(dag.values)
    try:
        dag.values = {**before, "tinf": 1.71}
        assert dag.outputs["k"] == pytest.approx(1 / (1 - dag.outputs["tau"] / 1.71))
        dag.values = {**before, "tinf": 0.5}          # past the ceiling: our curve has no answer, White's still does
        assert dag.outputs["k"] is None and dag.outputs["bclin"] is None
        assert dag.outputs["kw"] is not None and dag.outputs["kw"] > 1
    finally:
        dag.values = before


def test_white_inverse_round_trips_and_matches_gallery_export(eq):
    sys.path.insert(0, str(REPO / "gallery" / "data"))
    try:
        from export_hips_warren import two_zone
    finally:
        sys.path.pop(0)
    inv, fwd = eq["white_inverse"], eq["white_tau"]
    for alpha in (1.5, 3, 10, 14.6, 60):
        for tau in (0.05, 0.45, 0.97, 1.6):
            x = inv(tau, alpha, 0.638)
            assert fwd(x, alpha, 0.638) == pytest.approx(tau, abs=1e-10)
            assert float(two_zone(x, alpha)) == pytest.approx(tau, abs=1e-10)
    assert inv(0.8, 1, 0.638) == 0.8


def test_curve_graph_relations(eq):
    dag = eq["curve"]
    v, o = dag.values, dag.outputs
    assert o["a"] == pytest.approx(v["sigma"] / (100 * v["area"]))
    assert o["a"] == pytest.approx(LIN["a_per_ug"], rel=0.01)       # 13.1 m²/g on 3.53 cm²
    assert o["pix"] == pytest.approx(1.0161, abs=1e-4)
    # early bend: tau ≈ L − σ² L²/2 for both models, with the variances the graph writes
    small = 1e-3
    curve = small / (1 + small / v["tinf"])
    assert (small - curve) / (small ** 2 / 2) == pytest.approx(o["vc"], rel=1e-2)
    white = eq["white_tau"](small, v["alpha"], v["h"])
    assert (small - white) / (small ** 2 / 2) == pytest.approx(o["vw"], rel=1e-2)
    assert o["teq"] == pytest.approx(2 / o["vw"])


def test_addis_fits_reproduce_the_gallery_export(eq):
    fits = eq["addis_fits"]
    assert fits["n"] == LIN["fit_measured"]["n"]
    assert fits["measured"]["slope"] == pytest.approx(LIN["fit_measured"]["slope"], abs=5e-4)
    assert fits["measured"]["intercept"] == pytest.approx(LIN["fit_measured"]["intercept"], abs=5e-4)
    central = next(f for f in LIN["fits_linearised"] if f["which"] == "central")
    assert fits["linearised"]["slope"] == pytest.approx(central["slope_vs_linearised_hips"], abs=5e-4)


def test_pairplot_complete_rows_and_keep(pp):
    complete, pair = pp["complete"], pp["pair"]
    cols = list(pp["columns"].value)
    assert pair.shape == (len(complete), len(cols))
    assert complete[cols].notna().all().all() and (complete[cols] > 0).all().all()
    assert not complete["excluded"].any()
    assert set(pair.categories) == set(complete["site"])

    # a box on log EC (x) and log HIPS BC (y), then Keep: the same rows a pandas filter gives
    box = {"type": "box", "x_index": 0, "y_index": 1, "x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0}
    lx, ly = np.log10(complete[cols[0]]), np.log10(complete[cols[1]])
    expected = ((lx >= 0) & (lx <= 1) & (ly >= 0) & (ly <= 1)).to_numpy()
    try:
        pair.selection = box
        assert pair.get_mask().sum() == pytest.approx(expected.sum(), abs=1)   # float32 edges
        pair.keep()
        assert pair.get_active_mask().sum() == pytest.approx(expected.sum(), abs=1)
        assert pair.selection == {}
    finally:
        pair.reset()
    assert pair.get_active_mask().all()
