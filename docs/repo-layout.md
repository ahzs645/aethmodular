# Repo Layout

## Top-level Zones

- `src/`: package code and reusable library logic
- `attic/`: working, tested code with no current consumer (see
  [`attic/README.md`](../attic/README.md)) — do not import from `src/`,
  `scripts/`, `research/`, or notebooks
- `aethmodular_cli/`: dependency-light `aeth` command orchestration
- `tests/`: automated validation
- `research/`: notebook/data-heavy research assets
- `notebooks/`: active and archived analysis notebooks
- `scripts/`: operational scripts — `diagnostics/`, `pipelines/`, and `common/`
  (helpers shared between them; not research logic, and not shipped in the wheel)
- `gallery/`: notebook figure census + a React/D3 gallery over the filter
  dataset (see [`../gallery/README.md`](../gallery/README.md))
- `manuscript/`: citation tooling, bibliography sources and the HIPS paper (`hips/`) (needs `pandoc`)
- `docs/`: maintenance and usage docs

## Source Code

`src/` follows canonical imports:
- `src.analysis.*`
- `src.data.*`
- `src.core.*`
- `src.config.*`

`src.utils.*` no longer exists — it moved to `attic/utils/` on 2026-07-26 after
an audit found no live consumer. See [`attic/README.md`](../attic/README.md).

## Research

- `research/ftir_hips_chem/`: ETAD/FTIR/HIPS working assets and datasets
- `research/filter_combine/`: filter-combine source datasets (the rival loader
  implementations were retired 2026-07-26; the CSV/PKL data is still read by
  `research/spartan_ec_2026_06_16`)
- `research/archive/`: retired workspaces — see
  [`research/archive/README.md`](../research/archive/README.md)

Generated outputs under `research/**/output/` are ignored by default. Two
historical presentation decks remain tracked pending retention review.

## Notebook Organization

- `notebooks/analysis/absorption/`: ETAD absorption and ratio diagnostics
- `notebooks/analysis/meteorology/`: meteorology, seasonality, and map context notebooks
- `notebooks/analysis/data_availability/`: filter availability diagnostics
- `notebooks/qc/`: QC-focused notebooks (e.g., flow quality control)
- `notebooks/archive/`: legacy or superseded notebooks

## Reference Docs

`docs/` holds standing references. Dated investigation notes, meeting accounts
and snapshots (anything named `*-YYYY-MM-DD.md`) live in [`notes/`](notes/); the
dated `.json` summaries stay in `docs/` because exporters and tests read them by
path.

- [`open-items.md`](open-items.md): short, current list of human decisions and
  unfinished cleanup work; also records the quality-stack merge as explicitly
  declined. Its full text as of 14 Dec 2026 is in
  [`notes/open-items-2026-12-14.md`](notes/open-items-2026-12-14.md).

- [`carbon-provenance.md`](carbon-provenance.md): what each EC, OC, BC and HIPS
  column is and is not (ChemSpec EC/OC are FTIR-derived, not TOR), and the
  claim limits that follow.

- [`cleanup-history.md`](cleanup-history.md): detailed chronological cleanup
  record, including fixed defects, measurements, and rejected audit claims.

- [`plot-taxonomy.md`](plot-taxonomy.md): standing census of plot families,
  regression methods, comparison estimators, and figure-style variants.

- [`library-usage.md`](library-usage.md): supported imports, data-root and
  notebook workflow, plus replacements for inline research helpers.

- [`migration-paths.md`](migration-paths.md): directory, notebook, script, and
  import migration map.

- [`commands.md`](commands.md): stable diagnostics, notebook, pipeline,
  SPARTAN, and research-builder commands.

- [`gallery-data-pipeline.md`](gallery-data-pipeline.md): how the gallery's
  `public/data/` is rebuilt (`aeth gallery rebuild`), the Drive mirror, which
  sections are private, and the publishing checklist.

- [`spartan-network-data-pulls.md`](spartan-network-data-pulls.md): Davis FTIR
  and HIPS exports, public ChemSpec refresh, coverage reconciliation, and
  archive verification.

- [`aqrc-cli-access.md`](aqrc-cli-access.md): no-admin AQRC CLI setup, resume
  workflow, bounded reads, troubleshooting, limits and reusable agent skill.

- [`filter-optics-reference.md`](filter-optics-reference.md): SPARTAN PTFE
  filter spec (PT25DMCAN-PF03A, 3 μm pore, FEP ring), SPARTAN SSR + HIPS
  optical chain (MAC = 10 m² g⁻¹, public BC = Fabs / 10), IMPROVE filter +
  HIPS calibration history, every Warren White paper parameter we have a
  value for, and the parameters that are still open (SPARTAN `H`, `α`,
  HIPS wavelength).

- [`spartan-ftir-ec-recreation.md`](spartan-ftir-ec-recreation.md): what is
  documented about SPARTAN's FTIR EC calibration (AQRC Shiny app, Anwar 2025,
  Debus et al. 2022), how our SPARTAN-equivalent recreation was built and
  frozen, how closely it matches the published values, and what is still
  unknown. Presented values use SPARTAN's published EC, not the recreation.
