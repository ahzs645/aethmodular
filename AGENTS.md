# AGENTS.md

Guidance for AI agents (and new humans) working in this repo. This file is the
router: it holds the rules that apply everywhere, and points at the guide for
each area. **Read the area's guide before touching it.**

## Which guide to read

| Before touching | Read |
|---|---|
| `research/ftir_hips_chem/` — notebooks, `scripts/`, `workflows/` (the main active workspace) | [research/ftir_hips_chem/AGENTS.md](research/ftir_hips_chem/AGENTS.md) |
| `gallery/` — the React/D3 app and its exporters | [gallery/AGENTS.md](gallery/AGENTS.md) |
| `research/improve_hips_offset/next_tests_2026_04/` | [its AGENTS.md](research/improve_hips_offset/next_tests_2026_04/AGENTS.md) |
| `src/`, `aethmodular_cli/`, `scripts/`, `tests/`, `attic/` | [docs/repo-layout.md](docs/repo-layout.md), [docs/library-usage.md](docs/library-usage.md) |
| any `aeth` command | [docs/commands.md](docs/commands.md) |
| EC, OC, BC or HIPS numbers anywhere | [docs/carbon-provenance.md](docs/carbon-provenance.md) |
| seasonal statistics | [docs/site-seasonality.md](docs/site-seasonality.md) |
| PMF | [docs/pmf-implemented-workflow.md](docs/pmf-implemented-workflow.md) |
| the AQRC / Davis database | [docs/aqrc-cli-access.md](docs/aqrc-cli-access.md) |
| what still needs a decision | [docs/open-items.md](docs/open-items.md) |

Areas use different patterns (`src/` is a package with `src.*` imports;
`research/ftir_hips_chem/scripts/` is imported by putting it on `sys.path`;
`notebooks/archive/` is legacy). Do not mix them. Dated investigation notes are
in [docs/notes/](docs/notes/).

## Python environment

Python 3.13 is the recommended interpreter. The environment is defined by
`pyproject.toml` and `uv.lock`; create it with `uv sync --python 3.13 --extra vibes` and run
repo commands with `uv run`. Without `--extra vibes` (cvxpy) 14 VIBES-continuum and closeout-acceptance
tests fail on import; CI installs it the same way. Do not use the macOS system `python3`, which lacks
the scientific dependencies. Run `uv run aeth doctor` to verify the active
environment and data paths before executing notebooks or pipelines.

Machine-specific locations (Drive root, dataset overrides, `ZOER_URL`,
OpenResearch) go in the gitignored repo-root `.env`; `.env.example` lists every
variable. `aethmodular_cli/env.py` loads it from the central resolvers
(`pls_transfer.py` and so `data_paths.py`, `scripts/common/paths.py`, the CLI;
deliberately not `config.py`, whose hash the frozen audits pin), so never
write `/Users/<name>/...`, a Drive account, or a server URL into code, docs, or
receipts. Read the variable, and record paths with `env.display_path()`.

## Rules that hold everywhere

- **No machine paths in anything committed** — code, docs, receipts, or a
  notebook's stored outputs. The repository is public. Use the `.env` variables
  above and `env.display_path()`; `aeth notebook check` fails on a home directory
  or Drive account in a source cell or a stored output.
- **Exclusions are flags, not deletions.** Never drop rows by hand to exclude
  samples; add them to the exclusion registry with a reason. (Research:
  `scripts/outliers.py`; gallery: the export's exclusions.)
- **Carbon provenance.** ChemSpec EC/OC are FTIR-derived, not TOR; HIPS Fabs/MAC
  is an optical conversion, not an independent carbon measurement; TOR comes
  from IMPROVE, a different population. Details and claim limits:
  [docs/carbon-provenance.md](docs/carbon-provenance.md).
- **Comparison plots.** A panel with a 1:1 line reports an errors-in-variables
  (Deming) slope, not OLS alone; rank relationships by R², keeping signed `r`
  only where direction matters. Details: the research guide's "Regression on a
  comparison plot".
- **Seasons.** Name the calendar you used whenever you report a seasonal
  statistic, and select a registered calendar by name rather than redeclaring
  one inline ([docs/site-seasonality.md](docs/site-seasonality.md)).
- **Generated files.** Don't commit generated PNGs unless asked; regenerate
  gallery data with `aeth gallery rebuild` rather than hand-editing it.

## Reader-facing names for the calibration work

Figures, decks, notebooks and the gallery use the names agreed with Ann on
2026-09-23 in [docs/naming-conventions.md](docs/naming-conventions.md) (mirrored
in `gallery/app/src/lib/labels.ts`): **calibration set** (IMPROVE filters a model
is built on), **cross-validation** (IMPROVE sites held out of it), **test set**
(the Addis filters); "spline baseline" for AIRSpec; "raw spectra"; Deming only,
no OLS, on comparison plots. Internal codes (k, AIRSpec, held-out TOR) do not go
on reader-facing figures without those names.

## AQRC / Davis database access

For bounded live database reads, start with [docs/aqrc-cli-access.md](docs/aqrc-cli-access.md)
and `$aqrc-cli-access` when installed. Keep bridge tokens and Windows SQL
configuration private, and treat historical approval as no blanket
authorization for future policy changes; the guide's "For agents" section has
the rest.

## Where the old sections went

Code comments and docs cite sections of this file by name ("see AGENTS.md,
Data join quirks"). On 2026-12-14 they moved, unchanged, to:

| Section | Now in |
|---|---|
| Where things live; Organization conventions; Standard notebook setup cell; Plot style; The standard analysis recipe; Adding a new exclusion; Plotting module API; Reporting correlation / regression strength; Known gaps; Regression on a comparison plot ("For HIPS you do know sigma_x"); Figure resolution; Notebook coverage; Data join quirks; Agent rules (Do / Don't); Quick reference | [research/ftir_hips_chem/AGENTS.md](research/ftir_hips_chem/AGENTS.md) |
| Gallery maps and controls; Gallery charts: extend the shared pieces; Gallery data; the gallery-chart "Do" rule | [gallery/AGENTS.md](gallery/AGENTS.md) |
| Carbon measurement provenance | [docs/carbon-provenance.md](docs/carbon-provenance.md) |
| AQRC / Davis database access (full text) | [docs/aqrc-cli-access.md](docs/aqrc-cli-access.md), "For agents" |
| Python environment; Reader-facing names | this file |
