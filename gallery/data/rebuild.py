"""Rebuild the gallery data in the right order, checking each step's inputs first.

The gallery's newer data (AERONET, the Instruments section's aethalometer pages, the Research
diagnostics pages, the MAIA catalogue) is made by about twenty scripts that read each other's
outputs, local caches and the "Davis Data" Drive folder. This file lists them once, in dependency
order, with what each needs, so a rebuild runs the same way every time. The full guide is
docs/gallery-data-pipeline.md; its step table is generated from STEPS (`--markdown`).

    uv run aeth gallery plan                  # every step, and whether its inputs are present
    uv run aeth gallery rebuild               # run every step whose inputs are present
    uv run aeth gallery rebuild --fetch       # also the network steps (AERONET pulls, MAIA catalogue)
    uv run aeth gallery rebuild --only aeronet aeronet-sites availability
    uv run aeth gallery rebuild --from aethalometer
    uv run aeth gallery check --profile source   # source checks and compiled visibility; no data claim
    uv run aeth gallery check --profile public   # also reconcile the public snapshot
    uv run aeth gallery check                    # full research release, including private evidence
    uv run aeth gallery check-public          # only: private sections stay out of a public build
    uv run aeth gallery sizes                 # data per folder, with and without the private sections

A rebuild export whose inputs are missing is skipped, and its committed output is left as it is.
Missing check inputs are unavailable and make the check fail. No test failures are exempted.
A step after a failed one is skipped. Every run writes
research/ftir_hips_chem/output/tables/gallery_rebuild/last_run.json (gitignored): what ran, how long,
which data roots resolved, and the commit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "gallery/app"
DATA = APP / "public/data"
AREA = ROOT / "research/ftir_hips_chem"
AERONET_CACHE = AREA / "output/tables/aeronet_spartan"
RUN_LOG = AREA / "output/tables/gallery_rebuild/last_run.json"
SECTIONS = APP / "src/sections/sections.json"

sys.path.insert(0, str(ROOT))
try:  # the repo .env (Drive mirror, data roots), as every resolver loads it
    from aethmodular_cli.env import load_repo_env
    load_repo_env()
except ImportError:
    pass


# ----------------------------------------------------------------------------- inputs

def _data_paths():
    """research/ftir_hips_chem/scripts/data_paths, or None where it cannot be imported."""
    sys.path.insert(0, str(AREA / "scripts"))
    try:
        import data_paths
        return data_paths
    except Exception:  # noqa: BLE001 - a missing optional dependency must not stop the plan
        return None


def drive_root() -> Path | None:
    """The "Davis Data" root (AETHMODULAR_MAIA_DATA_ROOT, else data_paths' probing), when it exists."""
    env = os.environ.get("AETHMODULAR_MAIA_DATA_ROOT")
    if env:
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    dp = _data_paths()
    try:
        p = dp.maia_data_root() if dp else None
    except Exception:  # noqa: BLE001
        p = None
    return p if p and p.is_dir() else None


@dataclass(frozen=True)
class Need:
    """One input a step reads: a label for the plan and a check that it is there."""
    label: str
    check: Callable[[], bool]

    def ok(self) -> bool:
        try:
            return bool(self.check())
        except Exception:  # noqa: BLE001
            return False


def repo(rel: str) -> Need:
    return Need(rel, lambda: (ROOT / rel).exists())


def drive(rel: str) -> Need:
    return Need(f"Drive: {rel}", lambda: (r := drive_root()) is not None and (r / rel).exists())


def env_root(var: str, rel: str = "") -> Need:
    """A path below the directory an environment variable names (a layout some loaders require)."""
    return Need(f"${var}/{rel}".rstrip("/"), lambda: bool(os.environ.get(var)) and (Path(os.environ[var]).expanduser() / rel).exists())


def ftir_table(name: str) -> Need:
    return Need(f"FTIR local database: tables/{name}",
                lambda: (dp := _data_paths()) is not None and (dp.ftir_local_db() / "tables" / name).is_file())


AERONET_L15 = repo("research/ftir_hips_chem/output/tables/aeronet_spartan/inv_points_lev15.parquet")
WINDOWS = repo("gallery/app/public/data/weather/filters.json")
PICKLES = repo("research/ftir_hips_chem/processed_sites/df_Addis_Ababa_9am_resampled.pkl")
MINUTE = drive("Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv")
HOURLY = drive("Aethalometry Data/Kyan Data/MAIA data/JPL_cleaned_corrected_small_hourly.csv")
NODE = repo("gallery/app/node_modules")


# ----------------------------------------------------------------------------- steps

@dataclass(frozen=True)
class Step:
    key: str
    group: str            # fetch (network; only with --fetch), export, research, check
    run: tuple[str, ...]  # script path relative to the repo, then its arguments; or a command in gallery/app
    what: str
    writes: str
    needs: tuple[Need, ...] = ()
    after: tuple[str, ...] = ()
    tz: bool = False       # needs timezonefinder (not in the lock; added with `uv run --with`)
    node: bool = False     # an npm/npx command run in gallery/app
    note: str = ""
    order: int = field(default=0, compare=False)
    check_profile: str = "source"  # minimum check profile: source, public, research


CARBON_INPUTS = tuple(repo("gallery/app/public/data/" + path) for path in (
    "spartan_reference.json", "spartan_map.json", "weather/filters/ETAD.json",
    "weather/index.json", "hips_linearise/linearise.json", "pmf.json",
)) + (repo("docs/addis-reference-closure-2026-11-10.json"),)

STEPS: tuple[Step, ...] = (
    # --- network pulls: only with --fetch -------------------------------------------------------------
    Step("aeronet-fetch", "fetch", ("research/ftir_hips_chem/workflows/fetch_aeronet_spartan.py",),
         "AERONET Level 1.5 for every SPARTAN site's best station: raw downloads by year, every retrieval parsed",
         "research/ftir_hips_chem/output/tables/aeronet_spartan/ (gitignored, ~1 GB)", (WINDOWS,),
         note="resumable; add --refresh to re-download reprocessed years"),
    Step("aeronet-fetch-l20", "fetch", ("research/ftir_hips_chem/workflows/fetch_aeronet_spartan.py", "--level", "20"),
         "AERONET Level 2.0 for the same stations", "aeronet_spartan/*_lev20.parquet", (WINDOWS,), ("aeronet-fetch",)),
    Step("climate-normals", "fetch", ("research/ftir_hips_chem/workflows/fetch_climate_normals_era5.py",),
         "ERA5 monthly normals of temperature and precipitation for 1991-2020 at every SPARTAN site, to score the season calendars against",
         "gallery/app/public/data/weather/normals_1991_2020.json", (repo("gallery/app/public/data/spartan_map.json"),),
         note="sends only site coordinates to the Open-Meteo archive; the committed file is kept otherwise"),
    Step("spartan-pull", "fetch", ("scripts/pipelines/spartan_pull_and_summarize.py",),
         "SPARTAN's public files (spartan-cloud S3), reconciled with the local copy: rows SPARTAN drops are kept, a file with no rows is not installed, rows starting after the file's update are set aside",
         "data/spartan/raw/ (gitignored); research/spartan/inventory/ incl. sync_log.csv",
         note="--as-published takes the bucket as served; sync_log.csv lists what was kept, set aside or flagged"),
    Step("maia-catalog", "fetch", ("scripts/pipelines/maia_catalog.py", "catalog"),
         "MAIA portal and NASA CMR: target areas, layers, monitors, granule coverage", "research/maia/inventory/"),
    # --- gallery exports ----------------------------------------------------------------------------
    Step("focus-filters", "export", ("gallery/data/export_data.py",),
         "Focus-site physical filters and summaries, retaining central exclusion flags and reasons",
         "gallery/app/public/data/{filters,meta,correlation,composition,census,pmf}.json",
         (repo("research/ftir_hips_chem/Filter Data/unified_filter_dataset.pkl"),)),
    Step("spartan-reference", "export", ("gallery/data/export_spartan_reference.py",),
         "Public/lab SPARTAN chemistry and functional groups, retaining central exclusion flags",
         "gallery/app/public/data/spartan_reference.json",
         (repo("data/spartan/raw/FilterBased/ChemSpecPM25"),
          drive("Spartan/SPARTAN_HIPS_Batch1-51.v2.csv"),
          drive("EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/SPARTAN_FTIR data batch 2 and 3 resubmitted with MDLs.csv"),
          drive("EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/SPARTAN_FTIR data_batch 4_ Nov2022 to March2024 V2.xlsx"),
          drive("EC-HIPS-Aeth Comparison/Data/Lab deliverables/FTIR EC/spartan5_OCEC_V_F_OM.csv")), ("spartan-pull",)),
    Step("spartan-network", "export", ("gallery/data/export_spartan_network.py",),
         "Lazy network filter/native-spectrum assets, including central exclusions on native-only filters",
         "gallery/app/public/data/spartan_network/",
         (repo("gallery/app/public/data/spartan_reference.json"), repo("gallery/app/public/data/spartan_map.json"),
          env_root("AETHMODULAR_SPARTAN_FTIR_BUNDLE", "manifest.json"),
          env_root("AETHMODULAR_SPARTAN_HIPS_BUNDLE", "manifest.json")), ("focus-filters", "spartan-reference")),
    Step("spartan-scans", "export", ("gallery/data/export_spartan_scans.py",),
         "One file of raw PM2.5 and field-blank scans per site, copied from the per-filter files, for the PMF views",
         "gallery/app/public/data/spartan_network/scans/ and the scans entry of its index.json",
         (repo("gallery/app/public/data/spartan_network/index.json"),), ("spartan-network",)),
    Step("exclusion-flags", "export", ("gallery/data/export_spartan_network.py", "--refresh-exclusions"),
         "Refresh central exclusion flags in existing filter/reference/network snapshots, preserving measurements and source flags",
         "gallery/app/public/data/{filters,spartan_reference}.json and spartan_network/ filter shards",
         (repo("gallery/app/public/data/filters.json"), repo("gallery/app/public/data/spartan_reference.json"),
          repo("gallery/app/public/data/spartan_network/index.json")), ("focus-filters",)),
    Step("weather", "export", ("gallery/data/export_weather.py",),
         "ERA5 (and the Addis station) over each filter's sampling window; the filter windows every later step uses",
         "gallery/app/public/data/weather/",
         (repo("research/ftir_hips_chem/output/tables/weather_era5/spartan_hourly.parquet"), repo("data/spartan/raw/FilterBased/ChemSpecPM25")),
         ("spartan-pull",), tz=True, note="its ERA5 cache and the public ChemSpec files are local only; the committed weather/ is kept otherwise"),
    Step("spartan-composition", "export", ("gallery/data/export_spartan_composition.py",),
         "SPARTAN's PM2.5 mass reconstruction per filter, for the composition donut map",
         "gallery/app/public/data/spartan_composition.json",
         (repo("data/spartan/raw/FilterBased/ReconstrPM25"), repo("data/spartan/raw/FilterBased/ChemSpecPM25")), ("spartan-pull",),
         note="the public ReconstrPM25 and ChemSpecPM25 files are local only (`uv run aeth spartan pull`); the committed json is kept otherwise"),
    Step("aeronet", "export", ("gallery/data/export_aeronet.py",),
         "AERONET means over each filter's window (both levels whose parquet exists), daily series, stations",
         "gallery/app/public/data/aeronet/ and aeronet/lev20/", (AERONET_L15, WINDOWS), ("weather", "aeronet-fetch", "aeronet-fetch-l20"), tz=True),
    Step("aeronet-sites", "export", ("gallery/data/export_aeronet_sites.py",),
         "Per-site and per-season medians (AOD, AAOD, AAE, SSA, PM2.5/AOD, scale height) and MAIA targets, for the Map",
         "gallery/app/public/data/aeronet/sites_summary.json", (repo("gallery/app/public/data/aeronet/filters.json"),), ("aeronet",)),
    Step("aethalometer", "export", ("gallery/data/export_aethalometer.py",),
         "MA350 daily bins per site and each filter's overlap-weighted values (the Instruments section's base data)",
         "gallery/app/public/data/aethalometer/{index,sites}.json, filters/, daily/", (PICKLES, WINDOWS), ("weather",), tz=True),
    Step("aeth-filters", "export", ("gallery/data/export_aeth_filters.py",),
         "Smoothed BCc and ATN per filter for the Against the filters page", "aethalometer/filters_extra/", (PICKLES,), ("aethalometer",)),
    Step("aeth-quality", "export", ("gallery/data/export_aeth_quality.py",),
         "Daily QC series (flow, ATN, dual spot, smoothing) for the Data quality page", "aethalometer/quality/", (PICKLES,), ("aethalometer",)),
    Step("aeth-quality-minute", "export", ("gallery/data/export_aeth_quality_minute.py",),
         "Minute-level flow QC, rolling medians, tape advances, clean mask, and the flow_qc notebook's hourly flow ratio, fractions and checks (Jacros, Pasadena)", "aethalometer/quality/minute/",
         (MINUTE,), ("aeth-quality",)),
    Step("aeth-loading-k", "export", ("gallery/data/export_aeth_loading_k.py",),
         "Kyan's manual MA350 loading compensation on a grid of k: filter-window BC, BC-ATN correlation, tape-advance step, diurnal (Jacros, Pasadena)",
         "gallery/app/public/data/experimental/aeth_loading_k.json", (MINUTE,),
         note="reads the raw minute CSVs (~3 min each once Drive has them); the Aethalometer page 'Loading compensation k'"),
    Step("spartan-curve", "export", ("gallery/data/export_spartan_curve.py",),
         "SPARTAN's own HIPS curve: Delhi run-length test, Addis against the aethalometer, MAC at each ceiling, paired-experiment power",
         "gallery/app/public/data/experimental/spartan_curve.json",
         (repo("gallery/app/public/data/experimental/aeth_loading_k.json"), repo("gallery/app/public/data/hips_linearise/linearise.json"),
          repo("gallery/app/public/data/spartan_reference.json")),
         note="reads committed exports only; ~10 s"),
    Step("aeth-processing", "export", ("gallery/data/export_processing_comparison.py",),
         "Aligned ONA/CMA/DEMA minute comparison, adaptive windows, lag and daily agreement",
         "gallery/app/public/data/aethalometer/quality/processing.json", (MINUTE,),
         note="--sample explicitly exports the older repository's short Jacros record; never substitutes it for a full run"),
    Step("aeth-sources", "export", ("gallery/data/export_aeth_sources.py",),
         "The instruments' own AAE and source split against the gallery's, for the Sources page", "aethalometer/sources/instrument.json",
         (PICKLES,), ("aethalometer",), note="without the Drive's hourly files the hourly part is dropped"),
    Step("aeth-overview", "export", ("gallery/data/export_aeth_overview.py",),
         "Hourly record, high-BC episodes with minute traces, for the Overview page", "aethalometer/overview/", (MINUTE, HOURLY), ("aethalometer",)),
    Step("addis-study", "export", ("gallery/data/export_addis_study.py",),
         "Shlipak 2026 study context: saved Jacros IR BC, full-calendar coverage, named seasons and declared festival windows",
         "aethalometer/addis-study.json",
         (repo("gallery/app/public/data/aethalometer/overview/hourly/ETAD.json"),
          repo("gallery/app/public/data/aethalometer/overview/index.json"),
          repo("research/ftir_hips_chem/workflows/profiles/shlipak_2026.json"),
          repo("research/ftir_hips_chem/workflows/profiles/ec_bc_jpl_review.json")),
         ("aeth-overview",), note="saved hourly observations plus attributed source-material summaries and an analytical loading illustration; does not recreate raw QC or infer missing Central/source fractions"),
    Step("aeth-diurnal", "export", ("gallery/data/export_aeth_diurnal.py",),
         "Hour-of-day cycles (surface and column), the brown-carbon test, AERONET's daylight window", "aethalometer/diurnal/",
         (MINUTE, HOURLY, AERONET_L15), ("aethalometer", "aeronet"), tz=True),
    Step("improve-site-quantiles", "export", ("gallery/data/export_improve_site_quantiles.py",),
         "IMPROVE per-site quantiles of fields and per-filter ratios for the Ranking tab's network rank (IMPROVE data-use condition applies)",
         "improve_site_quantiles.json", (drive("Improve/IMPROVE_chem-mass-fabs_2026-04-22.xlsx"),)),
    Step("research-hips-optics", "export", ("gallery/data/export_research_hips_optics.py",),
         "HIPS raw optics and mass per area per filter (HIPS operating envelope)", "research/hips_optics/"),
    Step("research-addis-met", "export", ("gallery/data/export_research_addis_met.py",),
         "The Addis station's day on each sample date (PMF sources and weather)", "research/addis_met/"),
    Step("research-spartan-improve", "export", ("gallery/data/export_research_spartan_improve.py",),
         "SPARTAN vs IMPROVE from the notebooks' tracked tables", "research/spartan_improve/"),
    Step("research-improve-envelope", "export", ("gallery/data/export_research_improve_envelope.py",),
         "The IMPROVE network in loading space (IMPROVE data-use condition applies)", "research/improve_envelope/",
         (drive("Improve/IMPROVE_chem-mass-fabs_2026-04-22.xlsx"),)),
    Step("research-improve-origin", "export", ("gallery/data/export_research_improve_origin.py",),
         "IMPROVE HIPS at EC = 0, curvature, blank domain (ftir_26, ftir_37)", "research/improve_origin/",
         (drive("FTIR/local_db/tables/results_tor.csv"),)),
    Step("hips-linearise", "export", ("gallery/data/export_hips_linearise.py",),
         "Linearising HIPS at Addis: per-filter optical depths and the 10 Nov closure summary, and each SPARTAN site's "
         "reading from the 11 Nov screen for the linearised view (committed inputs only)",
         "hips_linearise/, src/lib/hipsSites.json",
         (repo("docs/addis-reference-closure-2026-11-10.json"), repo("docs/hips-network-2026-11-11.json"))),
    Step("hips-linearise-groups", "research", ("gallery/data/export_hips_linearise.py", "--improve-groups"),
         "IMPROVE sample members of the saved HIPS bend groups (local research data)", "research/hips_linearise_groups/",
         (repo("docs/addis-reference-closure-2026-11-10.json"), ftir_table("results_tor.csv"), ftir_table("results_hips.csv"))),
    Step("hips-improve-density", "export", ("gallery/data/export_hips_improve_density.py",),
         "Every IMPROVE filter on the HIPS bend, ungrouped: count grids (EC loading against optical depth, EC against Fabs) "
         "and the saturating curve fitted to single filters with site-resampled intervals (local TOR and HIPS tables; "
         "the committed json is kept otherwise)",
         "hips_linearise/improve_density.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"))),
    Step("hips-improve-groupings", "export", ("gallery/data/export_hips_improve_groupings.py",),
         "How the IMPROVE ceiling depends on the grouping: fine-binned loading and optical-depth histograms to regroup and "
         "refit in the browser, and the ceiling under 70 groupings with site-resampled intervals (local TOR and HIPS "
         "tables, ~6 min; the committed json is kept otherwise)",
         "hips_linearise/improve_groupings.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"))),
    Step("hips-ceiling-checks", "export", ("gallery/data/export_hips_ceiling_checks.py",),
         "Whether the IMPROVE HIPS ceiling is defensible: other instruments for the grouping, one ceiling within sites, "
         "single-filter fits with errors in both axes (errors from the Phoenix collocated samplers), other curve shapes, "
         "and what each does to the Addis fit (local TOR and HIPS tables and the cleaned IMPROVE FED cache, ~10 min)",
         "hips_linearise/ceiling_checks.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"),
          repo("research/ftir_hips_chem/output/improve_high_fabs_comparison/improve_valid_cleaned.csv"), repo("gallery/app/public/data/hips_linearise/linearise.json"))),
    Step("hips-warren", "export", ("gallery/data/export_hips_warren.py",),
         "Warren White's patterned-deposit model beside the IMPROVE curve: fits to the IMPROVE medians, the bend split between a "
         "screen and the rest, the ceiling in his trusted samples (local TOR and HIPS tables, ~2 min). Also writes the private, "
         "gitignored research/hips_drain_disc/pairs.json",
         "hips_linearise/warren.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"),
          repo("research/ftir_hips_chem/output/improve_high_fabs_comparison/improve_valid_cleaned.csv"))),
    Step("hips-periods", "export", ("gallery/data/export_hips_improve_periods.py",),
         "How the IMPROVE groups behind the ceiling are made by period and season: the groups, every group in every year, the bend in "
         "five-year windows, the same under other groupings (local TOR and HIPS tables, ~12 min)",
         "hips_linearise/improve_periods.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"))),
    Step("hips-csn", "export", ("gallery/data/export_hips_csn.py", "--aqs", "data/external/aqs_daily_spec"),
         "White et al. (2025)'s test rerun: IMPROVE against CSN Fabs at the four collocated cities, and the curve and White's model "
         "fitted to it (local HIPS and TOR tables; downloads about 90 MB of public EPA AQS files when missing, ~6 min)",
         "hips_linearise/csn.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"))),
    Step("hips-ceiling-evidence", "export", ("gallery/data/export_hips_ceiling_evidence.py",),
         "Which data set defines the HIPS ceiling: every tau_inf estimate by basis (IMPROVE, CSN, SPARTAN's own) with the Addis and "
         "Delhi fits each implies, HIPS against the aethalometers per site, and per-site ceilings against FTIR EC",
         "gallery/app/public/data/experimental/hips_ceiling_evidence.json",
         (PICKLES, repo("gallery/app/public/data/experimental/aeth_loading_k.json"), repo("gallery/app/public/data/experimental/spartan_curve.json"),
          repo("gallery/app/public/data/hips_linearise/improve_periods.json"), repo("gallery/app/public/data/hips_linearise/csn.json")),
         ("aeth-loading-k", "spartan-curve", "hips-periods", "hips-csn"), note="committed exports and the 9am pickles; ~70 s; the HIPS loading effect page 'Which ceiling, and one per site?'"),
    Step("hips-alpha-tau", "export", ("gallery/data/export_hips_alpha_tau.py",),
         "White's screen contrast alpha beside our ceiling tau_inf (mapping, both families on IMPROVE and CSN, Addis and Delhi "
         "consequences) and IMPROVE's filters past tau 0.45 and 1.016 by month, site type and a HIPS-free smoke flag",
         "gallery/app/public/data/experimental/hips_alpha_tau.json",
         (ftir_table("results_tor.csv"), ftir_table("results_hips.csv"), repo("gallery/app/public/data/hips_linearise/improve_periods.json"),
          repo("gallery/app/public/data/hips_linearise/csn.json"), repo("gallery/app/public/data/experimental/spartan_curve.json")),
         ("spartan-curve", "hips-periods", "hips-csn"), note="local TOR and HIPS tables (--cache <improve_all.parquet> skips the read; ~20 s with it); the HIPS loading effect page 'Warren's alpha and our ceiling'"),
    Step("spartan-filter-checks", "export", ("gallery/data/export_spartan_filter_checks.py",),
         "The Delhi placebo (FTIR EC per PM2.5 against run length: mass offset, FTIR, or composition) and whether Addis and Delhi "
         "filters above the 1:1 line are more than measurement error and real spread",
         "gallery/app/public/data/experimental/spartan_filter_checks.json",
         (repo("gallery/app/public/data/spartan_reference.json"), repo("gallery/app/public/data/hips_linearise/ceiling_checks.json")),
         ("spartan-curve",), note="field blanks and lots need SPARTAN spartan_Filters.csv (--hips-bundle or AETHMODULAR_SPARTAN_HIPS_BUNDLE); ~25 s"),
    Step("research-spectral", "export", ("gallery/data/export_research_spectral.py",),
         "The spectral and calibration diagnostics (1617 band, MAC choice, applicability, network map, …)", "research/spectral/",
         note="recomputes spartan_ec 08 where $AETHMODULAR_DRIVE_ROOT holds University/Research/Grad/Data/Davis Data"),
    Step("research-holdout-fabs", "export", ("gallery/data/export_holdout_fabs.py",),
         "Fabs of ftir_36/39's 40 locked holdout filters, rebuilt from the raw HIPS and checked against ftir_36's fits, "
         "so the Applicability page follows the MAC", "research/spectral/holdout_fabs.json",
         (drive("DAVIS/SPARTAN HIPS pulls/spartan_hips_raw_all.csv"), drive("Spartan/SPARTAN_HIPS_Batch1-51.v2.csv"),
          drive("DAVIS/ETAD FTIR/ETAD_metadata.csv"), drive("DAVIS/SPARTAN FTIR pulls/INDH/INDH_filters.csv")), ("research-spectral",)),
    Step("research-filter-only", "export", ("gallery/data/export_research_filter_only.py",),
         "Filter-only release: per-filter HIPS/FTIR EC pairs and its frozen transfer tables (refit in the browser)",
         "research/filter_only/",
         (repo("deliverables/filter_only_scientific_release_2026-09-11/data/diagnostic/analysis_points.parquet"),
          repo("deliverables/filter_only_scientific_release_2026-09-11/data/stability/performance_summary.parquet"),
          repo("deliverables/filter_only_scientific_release_2026-09-11/data/proportionality/proportionality_summary.parquet"))),
    Step("research-charcoal", "export", ("gallery/data/export_research_charcoal.py",),
         "Charcoal similarity per Addis filter: per-filter scores and the notebooks' tables (char_02/03/05–09, char_12 §6)",
         "research/charcoal/", note="reads research/ftir_etad_char/output/tables/char02…char12 and network/ when present, else the executed notebooks"),
    Step("research-lot-spectra", "export", ("gallery/data/export_research_lot_spectra.py",),
         "char_12 §4 PTFE lot comparison for any site: per-filter raw, 2nd-derivative and AIRSpec spectra (int16), lot, date, escape score and band means",
         "research/lot_spectra/",
         (drive("DAVIS/ETAD FTIR/ETAD_FTIR_spectra.csv"), drive("DAVIS/ETAD FTIR/etad_spectra_lotmap.csv"),
          drive("DAVIS/SPARTAN FTIR pulls/CHTS/CHTS_filters.csv"), drive("Spartan/SPARTAN_HIPS_Batch1-51.v2.csv"),
          drive("FTIR/runs/2026-06-24/ftir-spectra-2026-06-24.csv")),
         note="AETHMODULAR_FTIR_SPECTRA_DIR must point at Davis Data/FTIR"),
    Step("pilot-filters", "export", ("gallery/data/export_pilot_filters.py",),
         "The Ethiopia pilot filters (5 Adama quartz/PTFE pairs, 26 Bishoftu) as per-filter records for the filter drawer: "
         "TOR and its fractions, the frozen rank-70 FTIR EC, the Addis reference under the same model, and both corrected spectra",
         "gallery/app/public/data/pilot_filters.json, pilot_spectra.json",
         (repo("research/ftir_hips_chem/output/tables/vibes_fullrange/gallery_rank70_20261002/external/manifest.json"),
          repo("research/ftir_hips_chem/output/tables/adama_bishoftu_frozen_pilot/external_corrected.npz"),
          repo("research/spartan_ec_2026_06_16/tables/adama_char_soot_classification.csv"),
          repo("research/ftir_ec_calibration_2026_06_25/tables/adama_tor_vs_ftir.csv")),
         note="after research/ftir_hips_chem/workflows/migrate_vibes_external_rank70.py"),
    Step("analog-ladder", "export", ("gallery/data/export_analog_ladder.py",),
         "Seasonal analog calibrations at every cohort size 20–1000 under each selection rule, for the meeting page's analog picker",
         "gallery/app/public/data/meeting-r70/analog_ladder/",
         (repo("research/ftir_hips_chem/output/tables/analog_ladder_20261103/rank70_inputs.json"),),
         note="after research/ftir_hips_chem/workflows/run_analog_ladder_20261103.py (~25 min on 12 cores)"),
    Step("research-python-pmf", "export", ("gallery/data/export_python_pmf.py",),
         "Python PMF (Oct 2026): the independent Python PMF package's saved five-factor fits, rank screen, bootstrap profile bands, "
         "held-out total-OM predictions and QC inventory (its CSV/JSON/NPZ read as data; its code is never run)",
         "research/python_pmf/", (env_root("AETHMODULAR_PYTHON_PMF_DIR", "results/five_factor"),),
         note="AETHMODULAR_PYTHON_PMF_DIR must point at the extracted python_pmf folder (the Drive's Addis_PMF_01/02/03 zips)"),
    Step("optical-checks", "export", ("gallery/data/export_meeting_20261211_checks.py",),
         "HIPS held-month prediction, site chemistry, historical PMF tracers and volume replay",
         "meetings/optical-checks-20261211.json",
         CARBON_INPUTS,
         ("focus-filters", "spartan-reference", "exclusion-flags", "weather", "hips-linearise", "hips-ceiling-evidence"),
         note="reads experimental/hips_ceiling_evidence.json where it was built, else the same paired loadings from this page's committed file"),
    Step("seasonal-carbon", "export", ("gallery/data/export_meeting_20261211_carbon.py",),
         "Addis seasonal FTIR fractions, historical PMF and weather, HIPS and calibration sensitivity",
         "meetings/seasonal-carbon-20261211.json",
         CARBON_INPUTS + (repo("gallery/app/public/data/meetings/vibes-settings-20261116.json"),),
         ("focus-filters", "spartan-reference", "exclusion-flags", "weather", "hips-linearise")),
    Step("research-seasonal-carbon", "export", ("gallery/data/export_meeting_20261211_carbon.py", "--spectral"),
         "Compare Addis carbon with the saved robust Python PMF amplitudes on matching filters",
         "research/python_pmf/seasonal_carbon.json",
         CARBON_INPUTS + (repo("gallery/app/public/data/research/python_pmf/python_pmf.json"),),
         ("seasonal-carbon", "research-python-pmf")),
    Step("baseline-review", "research", ("research/ftir_hips_chem/workflows/run_portable_baseline_review.py",),
         "Existing-data physical-filter, baseline and chronological optical-disagreement diagnostics",
         "research/ftir_hips_chem/output/tables/baseline_review_20261102/",
         (repo("gallery/app/public/data/spartan_reference.json"),
          repo("gallery/app/public/data/research/lot_spectra/raw.bin"))),
    Step("baseline-seasonal-ml", "research", ("research/ftir_hips_chem/workflows/run_seasonal_spectral_ml.py",),
         "Whole-spectrum season classification and optical-disagreement prediction with temporal holdouts and grouped spectral-interval checks",
         "research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/",
         (repo("research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv"),
          repo("research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/native_method_arrays.npz"),
          repo("research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/boundary_sensitivity.csv"),
          repo("gallery/app/public/data/research/addis_met/filters.json")),
         ("baseline-review",),
         note="Uses completed native-control arrays; one physical filter per row. Requires no new sampling or source-calibration data."),
    Step("baseline-seasonal-ml-by-season", "research", ("research/ftir_hips_chem/workflows/run_seasonal_spectral_ml_by_season.py",),
         "Within-season spectral-region permutation checks on the complete Addis held-out cycle, using the same pooled training models",
         "research/ftir_hips_chem/output/tables/seasonal_spectral_ml_by_season_20261103/",
         (repo("research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json"),),
         ("baseline-seasonal-ml",)),
    Step("baseline-seasonal-ml-figures", "research", ("research/ftir_hips_chem/workflows/plot_seasonal_spectral_ml.py",),
         "Shared-style figures and matched-ID scan-QC summaries from the saved seasonal-ML results",
         "research/ftir_hips_chem/output/figures/seasonal_spectral_ml_20261103/",
         (repo("research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json"),),
         ("baseline-seasonal-ml",)),
    Step("baseline-spline-transitions", "research", ("research/ftir_hips_chem/workflows/run_spline_transition_sensitivity.py",),
         "Matched raw/corrected RF sensitivity to masking channels near documented AIRSpec spline transitions",
         "research/ftir_hips_chem/output/tables/spline_transition_sensitivity_20261103/",
         (repo("research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json"),),
         ("baseline-seasonal-ml",)),
    Step("baseline-seasonal-pmf", "research", ("research/ftir_hips_chem/workflows/run_seasonal_pmf_triangulation.py",),
         "Descriptive within-season triangulation with existing global PMF factor amplitudes; no prediction or new factor fit",
         "research/ftir_hips_chem/output/tables/seasonal_pmf_triangulation_20261103/",
         (repo("research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv"),
          repo("gallery/app/public/data/research/python_pmf/python_pmf.json"),
          repo("research/ftir_hips_chem/output/tables/baseline_existing_data_20261103/native_method_arrays.npz")),
         ("baseline-review",)),
    Step("baseline-seasonal-ml-checks", "research", ("research/ftir_hips_chem/workflows/run_seasonal_ml_checks.py",),
         "Lot and FTIR-EC controls for the seasonal ML: lot-held-fixed season tests, an EC-only line on every disagreement fold, and region tests on what that line misses",
         "research/ftir_hips_chem/output/tables/seasonal_ml_checks_20261103/",
         (repo("research/ftir_hips_chem/output/tables/seasonal_spectral_ml_20261103/seasonal_ml.json"),),
         ("baseline-seasonal-ml",),
         note="Needs SPARTAN spartan_Filters.csv (--lots, or AETHMODULAR_SPARTAN_HIPS_BUNDLE) for lots the native lot map lacks."),
    Step("research-baseline-lab", "export", ("gallery/data/export_baseline_lab.py",),
         "Graph-focused baseline investigation: linked filters, signed spectra, existing-data controls and calibration comparisons",
         "research/baseline_lab/",
         (repo("research/ftir_hips_chem/output/tables/baseline_review_20261102/filter_diagnostic_ledger.csv"),),
         ("baseline-review",),
         note="Native signed spectra use AETHMODULAR_ETAD_NATIVE_DIR; executed native-control, source-calibration and seasonal-ML tables are optional and labelled."),
    Step("ml-ftir13-spectra", "research", ("research/ftir_hips_chem/workflows/run_ftir13_spectra_20261104.py",),
         "ftir_13's two Addis calibrations refitted on raw and VIBES spectra, for the Protocols crossplot",
         "research/ftir_hips_chem/output/tables/ftir13_spectra_20261104/",
         note="reads the full500 bundle, the completed VIBES run and ftir_13's AIRSpec caches; stops unless it reproduces ftir_11 and ftir_13"),
    Step("ml", "export", ("gallery/data/export_ml.py",),
         "The Machine learning section: the notebooks' model-fitting results, as they ran (static)", "ml/",
         after=("research-spectral", "ml-ftir13-spectra")),
    Step("season-composition", "export", ("gallery/data/export_season_composition.py",),
         "Addis FTIR EC by season against the TOR yardstick: season or composition",
         "gallery/app/public/data/experimental/season_composition.json",
         (repo("research/ftir_hips_chem/output/tables/season_composition_20261103/receipt.json"),),
         note="reads run_season_composition_20261103.py's tables; does not refit"),
    Step("continuum-baseline", "export", ("gallery/data/export_continuum_baseline.py",),
         "Why FTIR EC under-reads at Addis: the BC continuum, the PTFE-anchored background and the aethalometer checks",
         "gallery/app/public/data/experimental/continuum_baseline.json",
         (repo("research/ftir_hips_chem/output/tables/transfer_diagnosis_20261102/fit_receipt.json"),),
         note="reads the 2-3 Nov transfer-diagnosis tables; does not refit"),
    Step("continuum-closeout-review", "export", ("gallery/data/export_continuum_baseline.py",
         "--saved-export", "research/ftir_hips_chem/output/tables/closeout_20261107/frozen_public/continuum_baseline.json",
         "--saved-sha256", "90b8e16bfcb002db7e6bc7553d190c94f462753182fcb80d5bacc1c65a2111c9",
         "--source-scores", "research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2",
         "--output", "gallery/review/closeout_20261107/continuum_baseline.json"),
         "Corrected common-filter source scores on the frozen November display export, preserving historical target values and dates",
         "gallery/review/closeout_20261107/continuum_baseline.json",
         tuple(repo(f"research/ftir_hips_chem/output/tables/closeout_20261107/{name}") for name in
               ("frozen_public/continuum_baseline.json", "source_scores_v2/baseline_scoreboard.csv",
                "source_scores_v2/baseline_scoreboard_filters.csv", "source_scores_v2/baseline_scoreboard_receipt.json")),
         note="review artifact only; validates the frozen base hash and score/ledger receipt; does not refit or update the live data directory"),
    Step("closeout-figure-ledger", "research", ("research/ftir_hips_chem/workflows/audit_closeout_figures_20261107.py",
         "--source-scores", "research/ftir_hips_chem/output/tables/closeout_20261107/source_scores_v2"),
         "Bind the six review figures to their distinct physical-filter populations, references, calendars and verified source-score receipt",
         "research/ftir_hips_chem/output/tables/closeout_20261107/figure_audit/",
         tuple(repo(f"research/ftir_hips_chem/output/tables/closeout_20261107/{name}") for name in
               ("frozen_public/continuum_baseline.json", "frozen_public/filters.json", "decision_bundle/MANIFEST.json",
                "decision_bundle/improve_meta.csv", "decision_bundle/addis_meta.csv", "decision_bundle/network_meta.csv",
                "decision_bundle/wn_full.npy", "source_scores_v2/baseline_scoreboard.csv",
                "source_scores_v2/baseline_scoreboard_filters.csv", "source_scores_v2/baseline_scoreboard_receipt.json",
                "source_scores_v2/epo_resolution_control.csv", "source_scores_v2/epo_resolution_control_filters.csv")),
         note="one versioned audit; no fitting and no overwrite of an existing receipt; use the script's --output for a subsequent audit"),
    Step("vibes-newton", "export", ("gallery/data/export_vibes_newton.py",),
         "VIBES solved to convergence: the v2 run against 19 Oct, the L-BFGS-B port, band areas and the Addis early-stop checks",
         "gallery/app/public/data/experimental/vibes_newton.json",
         (repo("research/ftir_hips_chem/output/tables/network_baselines_v2_20261103/MANIFEST.json"),
          repo("research/ftir_hips_chem/output/tables/vibes_newton_20261103/addis_premature_checks.csv"),),
         note="reads the saved run tables; does not refit"),
    Step("vibes-background", "export", ("gallery/data/export_vibes_background.py",),
         "The 87-blank rank-70 VIBES background at full precision for the browser solver",
         "gallery/app/public/data/experimental/vibes_background.json",
         (repo("research/ftir_hips_chem/output/tables/network_baselines_20261019/vibes_bundle/background_model.npz"),),
         note="also writes the mean and components to vibes_background.bin"),
    Step("vibes-comparison", "export", ("gallery/data/export_vibes_comparison.py",),
         "SPARTAN scan library and exact archived pyvibes inputs for comparison at fixed and refitted noise scales",
         "gallery/app/public/data/experimental/vibes_comparison.json",
         (repo("gallery/app/public/data/spartan_network/index.json"),
          *(repo(f"research/ftir_hips_chem/output/tables/network_baselines_{run}/{f}")
            for run in ("20261019", "20261203") for f in (
                "vibes_bundle/cases.csv", "vibes_bundle/background_model.npz", "vibes_bundle/X_model_grid.npy",
                "vibes_baselines_model_grid.npy", "vibes_fit_diagnostics.csv")),
          repo("research/ftir_hips_chem/output/tables/network_baselines_v2_20261103/vibes_fit_diagnostics.csv"),
          repo("research/ftir_hips_chem/output/tables/vibes_fullrange/interpretation_20261002/benchmark/pls_full_pool_uncapped_full.npz")),
         ("spartan-network", "vibes-background"),
         note="also writes float32 blocks under experimental/vibes_comparison/ and completes missing PM2.5 Newton predictions on the same 87-blank model for EC ranking"),
    Step("vibes-validation", "export", ("gallery/data/export_vibes_validation.py",),
         "Independent VIBES blank/continuum controls, checked physical-filter identities, recovery curves and measured runtime",
         "gallery/app/public/data/baseline_validation.json",
         (repo("research/ftir_hips_chem/output/tables/vibes_continuum_check/RUN.json"),),
         note="reads the bounded local check; does not refit a calibration or launch a cloud runtime"),
    Step("availability", "export", ("gallery/data/export_availability.py",),
         "Sites → Data availability, including the AERONET photometer view", "gallery/app/public/data/availability.json",
         (repo("gallery/app/public/data/aeronet/stations.json"),), ("aeronet", "aeronet-sites")),
    # --- research outputs that are not gallery data ---------------------------------------------------
    Step("diurnal-coverage", "research", ("research/ftir_ec_phase3/scripts/ma350_diurnal_coverage.py",),
         "24 h vs AERONET-hours Red BCc ratio (AERONET_SPARTAN_2026-08-22.md, corrected 2026-10-27)",
         "research/ftir_ec_phase3/output/tables/aeronet/diurnal_coverage_correction.csv", (MINUTE,)),
    # --- checks ---------------------------------------------------------------------------------------
    Step("chart-index", "check", ("npm", "run", "index:charts"), "Regenerate the ⌘K chart index", "gallery/app/src/chartIndex.json", (NODE,), node=True),
    Step("typecheck", "check", ("npx", "tsc", "-b"), "Typecheck the gallery", "-", (NODE,), ("chart-index",), node=True),
    Step("node-tests", "check", ("npm", "run", "test:source"), "Data-independent Node behavior and contract checks", "gallery_rebuild/node-source.json", (NODE,), ("chart-index",), node=True,
         note="all failures, skips and TODOs are fatal; data readers are declared in scripts/test-inputs.json"),
    Step("node-data-public", "check", ("npm", "run", "test:data:public"), "Scientific reconciliation on publishable gallery exports", "gallery_rebuild/node-data-public.json", (NODE,), ("chart-index",), node=True,
         note="minimum profile: public; missing declared inputs are unavailable, never passed", check_profile="public"),
    Step("node-data-research", "check", ("npm", "run", "test:data:research"), "Scientific reconciliation requiring research exports or saved analysis tables", "gallery_rebuild/node-data-research.json", (NODE,), ("chart-index",), node=True,
         note="minimum profile: research; retains the legacy baseline, VIBES and similarity checks", check_profile="research"),
    Step("python-tests", "check", ("-m", "pytest", "-q", "tests/test_gallery_rebuild.py", "tests/test_gallery_sections.py",
                                   "tests/test_aeronet_gallery.py", "tests/test_aeronet_sites_export.py", "tests/test_availability_aeronet.py",
                                   "tests/test_aeth_quality_export.py", "tests/test_aeth_quality_minute.py", "tests/test_aeth_sources_export.py",
                                   "tests/test_aeth_diurnal_export.py", "tests/test_aeth_overview_export.py", "tests/test_gallery_research_hips_met.py",
                                   "tests/test_gallery_research_spectral.py", "tests/test_maia_catalog.py", "tests/test_gallery_publication.py",
                                   "tests/test_gallery_continuum_publication.py", "tests/test_paper_comparison.py", "tests/test_addis_study_export.py",
                                   "tests/test_source_apportionment_model.py", "tests/test_aethalometer_model_clipping.py", "tests/test_site_corrections.py",
                                   "tests/test_spartan_update_check.py", "tests/test_candidate_metrics.py", "tests/test_epo_validation.py",
                                   "tests/test_vibes_continuum_regeneration.py", "tests/test_closeout_workflow_inputs.py",
                                   "tests/test_continuum_source_refresh.py",
                                   "tests/test_closeout_source_acceptance.py", "tests/test_source_qc.py", "tests/test_source_scores_control.py",
                                   "tests/test_closeout_figure_audit.py",
                                   "--deselect", "tests/test_aeth_quality_export.py::test_bins_line_up_with_the_daily_export",
                                   "--deselect", "tests/test_gallery_research_spectral.py::test_raw_site_similarity_from_the_drive"),
         "The pipeline's source and synthetic-data pytest checks", "-", tz=True),
    Step("python-data-tests", "check", ("-m", "pytest", "-q", "tests/test_aeth_quality_export.py::test_bins_line_up_with_the_daily_export"),
         "Reconcile exported sampling bins with the saved daily instrument records", "-",
         tuple(repo(f"research/ftir_hips_chem/processed_sites/df_{name}_9am_resampled.pkl")
               for name in ("Beijing", "Delhi", "JPL", "Addis_Ababa", "Jacros")),
         note="minimum profile: research; all five recorded instrument inputs are required", check_profile="research"),
    Step("python-drive-tests", "check", ("-m", "pytest", "-q", "tests/test_gallery_research_spectral.py::test_raw_site_similarity_from_the_drive"),
         "Rebuild ftir_52's raw site similarity from the Davis Data spectra", "-",
         (drive("DAVIS/ETAD FTIR/ETAD_metadata.csv"), drive("DAVIS/SPARTAN FTIR pulls/INDH/INDH_filters.csv")),
         note="minimum profile: research; reads Google Drive, minutes when its files are not cached", check_profile="research"),
    Step("public-build", "check", ("gallery/data/rebuild.py", "check-public"),
         "Compile public visibility and check the publication archive", "-", (NODE,), ("typecheck",),
         note="source profile checks compiled visibility only; public/research also check packed data"),
)
STEPS = tuple(Step(**{**s.__dict__, "order": i}) for i, s in enumerate(STEPS))
BY_KEY = {s.key: s for s in STEPS}
CHECK_PROFILES = ("source", "public", "research")


def command(step: Step) -> tuple[list[str], Path]:
    if step.node:
        return list(step.run), APP
    uv = shutil.which("uv")
    py = (["uv", "run", "--no-sync"] + (["--with", "timezonefinder"] if step.tz else []) + (["--with", "pytest"] if step.key.startswith("python-") else []) + ["python"]) \
        if uv else [sys.executable]
    first = list(step.run)
    return py + ([str(ROOT / first[0])] + first[1:] if not first[0].startswith("-") else first), ROOT


def status(step: Step) -> tuple[str, list[str]]:
    missing = [n.label for n in step.needs if not n.ok()]
    script = step.run[0]
    if not step.node and not script.startswith("-") and not (ROOT / script).exists():
        missing.insert(0, f"script {script}")
    return ("ready" if not missing else "blocked"), missing


# ----------------------------------------------------------------------------- run

def select(args) -> list[Step]:
    steps = [s for s in STEPS if args.fetch or s.group != "fetch"]
    if args.only:
        unknown = [k for k in args.only if k not in BY_KEY]
        if unknown:
            raise SystemExit(f"unknown step(s) {unknown}; see `aeth gallery plan`")
        steps = [BY_KEY[k] for k in args.only]
    if args.from_step:
        start = BY_KEY[args.from_step].order
        steps = [s for s in steps if s.order >= start]
    if args.skip:
        steps = [s for s in steps if s.key not in args.skip]
    if not args.checks and not args.only:
        steps = [s for s in steps if s.group != "check"]
    return sorted(steps, key=lambda s: s.order)


def roots() -> dict[str, str | None]:
    r = drive_root()
    return {"drive (Davis Data)": str(r) if r else None,
            "AETHMODULAR_DRIVE_ROOT": os.environ.get("AETHMODULAR_DRIVE_ROOT"),
            "aeronet cache": str(AERONET_CACHE) if AERONET_CACHE.is_dir() else None}


def plan(steps: list[Step]) -> None:
    print("data roots:")
    for k, v in roots().items():
        print(f"  {k:24} {v or '— not found'}")
    print()
    for s in steps:
        st, missing = status(s)
        mark = "✓" if st == "ready" else "·"
        print(f"{mark} {s.key:26} [{s.group}] {s.what}")
        for m in missing:
            print(f"      missing: {m}")


def check_steps(profile: str) -> list[Step]:
    """A public publication does not claim validation of omitted private research."""
    level = CHECK_PROFILES.index(profile)
    steps = [s for s in STEPS if s.group == "check" and CHECK_PROFILES.index(s.check_profile) <= level]
    if profile == "source":
        steps = [replace(s, run=(*s.run, "--source-only")) if s.key == "public-build" else s for s in steps]
    return steps


def run(steps: list[Step], dry: bool, profile: str | None = None) -> int:
    log = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"),
           "dirty": bool(git("status", "--porcelain", "--", "gallery", "research", "scripts")), "roots": roots(), "steps": []}
    if profile:
        log["check_profile"] = profile
        selected_keys = {s.key for s in steps}
        log["checks_outside_scope"] = [s.key for s in STEPS if s.group == "check" and s.key not in selected_keys]
    failed: set[str] = set()
    for s in steps:
        st, missing = status(s)
        cmd, cwd = command(s)
        entry = {"step": s.key, "command": " ".join(cmd), "cwd": str(cwd.relative_to(ROOT)) or "."}
        if [d for d in s.after if d in failed]:
            entry["status"] = f"skipped: {', '.join(d for d in s.after if d in failed)} failed"
            failed.add(s.key)
        elif st == "blocked":
            entry["status"] = ("unavailable: missing " if s.group == "check" else "skipped: missing ") + "; ".join(missing)
            entry["missing_inputs"] = missing
            if s.group == "check" and not dry:
                failed.add(s.key)
        elif dry:
            entry["status"] = "would run"
        else:
            print(f"\n=== {s.key}: {' '.join(cmd)}", flush=True)
            t0 = time.time()
            try:
                code = subprocess.run(cmd, cwd=cwd).returncode
            except OSError as exc:
                code = 1
                entry["error"] = str(exc)
            entry["seconds"] = round(time.time() - t0, 1)
            entry["status"] = "ok" if code == 0 else f"failed (exit {code})"
            if code:
                failed.add(s.key)
        log["steps"].append(entry)
    print("\nsummary:")
    for e in log["steps"]:
        print(f"  {e['step']:26} {e['status']}" + (f"  ({e['seconds']} s)" if "seconds" in e else ""))
    if not dry:
        log["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        log["exit_code"] = 1 if failed else 0
        RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
        RUN_LOG.write_text(json.dumps(log, indent=1))
        print(f"\nrun log: {RUN_LOG.relative_to(ROOT)}")
    return 1 if failed else 0


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip()


# ----------------------------------------------------------------------------- the public build

def private_sections() -> dict[str, dict]:
    return {k: s for k, s in json.loads(SECTIONS.read_text())["sections"].items() if not s.get("public")}


def published_sections() -> dict[str, dict]:
    """Flagged sections a public build compiles and publishes: listed ("public": true) or left out of the menu ("unlisted")."""
    return {k: s for k, s in json.loads(SECTIONS.read_text())["sections"].items() if s.get("public")}


def section_markers(sections: dict[str, dict] | None = None) -> dict[str, set[str]]:
    """Per section (the private ones by default): the data paths its own code fetches (string literals
    under its data folders). None of a private section's may appear in a public build."""
    out: dict[str, set[str]] = {}
    for key, s in (private_sections() if sections is None else sections).items():
        folders = [d.strip("/") for d in s.get("data", [])]
        pat = re.compile(r"""['"`]((?:%s)/[A-Za-z0-9_./${}-]+?\.json)['"`]""" % "|".join(map(re.escape, folders)))
        found = set()
        for f in (APP / "src/sections" / key).rglob("*.ts*"):
            found |= {m for m in pat.findall(f.read_text()) if "${" not in m}
        out[key] = found
    return out


def check_public(source_only: bool = False) -> int:
    """Build with VITE_PUBLIC_BUILD=1 and confirm no private section's data paths are in the bundle, then
    confirm the publish packer leaves the private data folders out of the archive. A published section
    (listed or unlisted) must be the other way round: its data paths in the bundle and its data in the archive."""
    markers = section_markers()
    shown = section_markers(published_sections())
    problems = [f"section {k} has no data-path literals to check" for k, m in {**markers, **shown}.items() if not m]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "site"
        env = {**os.environ, "VITE_PUBLIC_BUILD": "1", **({"GALLERY_BUNDLE_ONLY": "1"} if source_only else {})}
        r = subprocess.run(["npx", "vite", "build", "--outDir", str(out), "--emptyOutDir"], cwd=APP, env=env, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            print("public build failed")
            return 1
        bundle = "".join(p.read_text(errors="ignore") for p in (out / "assets").glob("*.js"))
        for key, ms in markers.items():
            leaked = sorted(m for m in ms if m in bundle)
            print(f"section {key}: {len(ms)} data paths checked, {len(leaked)} in the public bundle")
            problems += [f"{key}: {m} is in the public bundle" for m in leaked]
        for key, ms in shown.items():
            missing = sorted(m for m in ms if m not in bundle)
            print(f"published section {key}: {len(ms)} data paths checked, {len(missing)} missing from the public bundle")
            problems += [f"{key}: {m} is not in the public bundle" for m in missing]
        if source_only:
            for p in problems:
                print("PROBLEM:", p)
            print("public source visibility: OK" if not problems else "public source visibility: NOT OK")
            print("Data availability and publication archive not evaluated in the source profile.")
            return 1 if problems else 0
        sys.path.insert(0, str(ROOT / "gallery/share"))
        import publish_pages  # noqa: E402
        import tarfile
        archive = Path(tmp) / "data.tar.gz"
        publish_pages.pack_data(archive)
        with tarfile.open(archive) as tar:
            names = tar.getnames()
        dirs = [d.strip("/") for s in private_sections().values() for d in s.get("data", [])]
        leaked = [n for n in names if any(n == d or n.startswith(d + "/") for d in dirs)]
        print(f"publish archive: {len(names)} files, {len(leaked)} from private sections")
        problems += [f"archive carries {n}" for n in leaked[:10]]
        for key, s in published_sections().items():
            n = sum(any(x.startswith(d.strip("/") + "/") for d in s.get("data", [])) for x in names)
            print(f"publish archive: {n} files from published section {key}")
            if not n:
                problems.append(f"archive carries no data for published section {key}")
    for p in problems:
        print("PROBLEM:", p)
    print("public build: OK" if not problems else "public build: NOT OK")
    return 1 if problems else 0


def sizes() -> int:
    priv = {d.strip("/") for s in private_sections().values() for d in s.get("data", [])}
    rows: dict[str, list[int]] = {}
    for f in DATA.rglob("*"):
        if f.is_file():
            rel = f.relative_to(DATA).parts
            top = rel[0] if len(rel) > 1 else "(top-level files)"
            r = rows.setdefault(top, [0, 0, 0])
            body = f.read_bytes()
            r[0] += len(body)
            r[1] += len(gzip.compress(body, 6))
            r[2] += 1
    print(f"{'folder':28} {'MB':>7} {'gz MB':>7} {'files':>6}")
    tot, pub = [0, 0], [0, 0]
    for k, (raw, gz, n) in sorted(rows.items(), key=lambda x: -x[1][0]):
        print(f"{k[:28]:28} {raw / 1e6:7.2f} {gz / 1e6:7.2f} {n:6d}" + ("  (private)" if k in priv else ""))
        tot = [tot[0] + raw, tot[1] + gz]
        if k not in priv:
            pub = [pub[0] + raw, pub[1] + gz]
    print(f"\nall data:             {tot[0] / 1e6:7.1f} MB ({tot[1] / 1e6:.1f} MB gzipped)")
    print(f"public build's data:  {pub[0] / 1e6:7.1f} MB ({pub[1] / 1e6:.1f} MB gzipped)")
    print(f"private sections:     {(tot[0] - pub[0]) / 1e6:7.1f} MB ({(tot[1] - pub[1]) / 1e6:.1f} MB gzipped)")
    return 0


DOC = ROOT / "docs/gallery-data-pipeline.md"
DOC_BEGIN = "<!-- STEPS:BEGIN (generated by `uv run aeth gallery markdown`; do not edit by hand) -->"
DOC_END = "<!-- STEPS:END -->"


def doc_table(text: str) -> str:
    """The table currently between the markers in docs/gallery-data-pipeline.md."""
    return text.split(DOC_BEGIN, 1)[1].split(DOC_END, 1)[0].strip("\n") + "\n"


def write_doc() -> None:
    text = DOC.read_text()
    head, rest = text.split(DOC_BEGIN, 1)
    DOC.write_text(head + DOC_BEGIN + "\n" + markdown() + DOC_END + rest.split(DOC_END, 1)[1])


def markdown() -> str:
    """The step table docs/gallery-data-pipeline.md carries between its STEPS markers."""
    lines = ["| # | step | group | what it makes | writes | needs | runs after |", "|---|---|---|---|---|---|---|"]
    for s in STEPS:
        needs = "<br>".join(n.label for n in s.needs) or "—"
        after = ", ".join(s.after) or "—"
        cmd = " ".join(s.run) if s.node else s.run[0] + (" " + " ".join(s.run[1:]) if len(s.run) > 1 else "")
        what = s.what + (f" ({s.note})" if s.note else "")
        lines.append(f"| {s.order + 1} | `{s.key}` | {s.group} | {what}<br>`{cmd}` | `{s.writes}` | {needs} | {after} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    for name in ("plan", "rebuild"):
        p = sub.add_parser(name)
        p.add_argument("--fetch", action="store_true", help="include the network steps (SPARTAN and AERONET pulls, MAIA catalogue)")
        p.add_argument("--checks", action="store_true", help="finish with the check steps (chart index, typecheck, tests)")
        p.add_argument("--only", nargs="+", metavar="STEP", help="run just these steps")
        p.add_argument("--from", dest="from_step", choices=sorted(BY_KEY), help="start at this step")
        p.add_argument("--skip", nargs="+", default=[], metavar="STEP")
        p.add_argument("--dry-run", action="store_true", help="show what would run")
    checks = sub.add_parser("check", help="strict source/public/research verification; missing checks are failures")
    checks.add_argument("--profile", choices=CHECK_PROFILES, default="research",
                        help="source: code only; public: code and public snapshot; research (default): all declared evidence")
    public = sub.add_parser("check-public", help="private sections stay out of a public build and the publish archive")
    public.add_argument("--source-only", action="store_true", help="check compiled visibility without claiming data availability")
    sub.add_parser("sizes", help="data per folder, with and without the private sections")
    md = sub.add_parser("markdown", help="print the step table for docs/gallery-data-pipeline.md")
    md.add_argument("--write", action="store_true", help="write it into the doc between its markers")
    args = ap.parse_args(argv)
    if args.cmd == "markdown":
        if args.write:
            write_doc()
            print(f"wrote the step table into {DOC.relative_to(ROOT)}")
        else:
            print(markdown(), end="")
        return 0
    if args.cmd == "sizes":
        return sizes()
    if args.cmd == "check-public":
        return check_public(source_only=args.source_only)
    if args.cmd == "check":
        code = run(check_steps(args.profile), dry=False, profile=args.profile)
        if args.profile != "source":
            sizes()
        return code
    if args.cmd in (None, "plan"):
        if args.cmd is None:
            args = ap.parse_args(["plan"])
        plan(select(args))
        return 0
    return run(select(args), dry=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
