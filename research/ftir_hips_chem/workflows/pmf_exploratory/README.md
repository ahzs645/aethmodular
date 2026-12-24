# Exploratory PMF scripts (December 2026)

Two sets of scripts from a review of source apportionment at Addis Ababa. They are options, for comparison only.
**The default PMF is still the published one**: five factors from the FTIR spectra of 102 filters of 2023, with its
factor order, names and `K_F` contributions. `aeth pmf published-build` and `published-score` apply it to new filters
(see [the PMF workflow](../../../../docs/pmf-implemented-workflow.md)). These exploratory fits stay separate from the gallery. The blank-set notebook runs check 14.

| Folder | Question | Inputs |
|---|---|---|
| `chemistry/` | What would PMF of the public filter chemistry give, and can it score later filters? | Files in this repository |
| `published_checks/` | Can the published solution be reproduced and applied to new filters and other sites? | Laboratory FTIR spectra (private) |

Run each script by its path with the repository environment, in number order:

```bash
uv run python research/ftir_hips_chem/workflows/pmf_exploratory/chemistry/01_published_contributions.py
```

## `chemistry/`

The solver in `pmf_chem.py` minimises the PMF objective with non-negative factors from many random starts. It is not
EPA PMF5 or ME-2. It reads 20 species and PM2.5 mass for 244 filters (December 2022 to March 2026).

| Script | What it does | Time |
|---|---|---|
| `01_published_contributions.py` | Joins the published `GF` and `K_F` to the chemistry; compares the two kinds of share | seconds |
| `02_uncertainty_units.py` | Tests what area or volume the XRF uncertainties refer to | seconds |
| `03_rank_scan.py` | Signal-to-noise by species; fits with 2 to 9 factors | 3 min |
| `04_profiles.py 5` | Profiles, months and correlation with the published factors | seconds |
| `05_bootstrap.py 5` | Block bootstrap; saves the base fit that 06, 09 and 11 read | 2 min |
| `06_displacement.py 5 4 15` | How far each profile value can move for a given rise in Q | 3 min |
| `07_sensitivity.py 5` | Refits under other error models, species and periods | 1 min |
| `08_project_later_filters.py 5 2024-07-01` | Fixes profiles on earlier filters, scores later ones; add `noions` to drop the ions | seconds |
| `09_validate.py` | Compares factors with measurements not used in the fit, season, weekday and other sites | seconds |
| `10_compare_scoring_methods.py` | Fixed profiles, bounded refit, random forest and ridge on the same later filters | 1 min |
| `11_figures.py` | Three figures; needs 01, 05, 08 and 09 | seconds |
| `12_release_check.py FILE` | Compares the committed ions with a newer public release; follows Mn at every site | seconds |
| `13_export_cli_inputs.py` | Writes X and U for `aeth pmf fit` | seconds |

Inputs are the gallery's committed `spartan_reference.json`, aethalometer and weather files, and
`Filter Data/ETAD Factor Contributions .csv`. Only `12` needs a download: the site's ChemSpec PM2.5 CSV, from
`aeth spartan pull` or the SPARTAN website. Tables and figures go to the gitignored
`research/ftir_hips_chem/output/tables/pmf_exploratory/chemistry/`, or to `AETHMODULAR_PMF_OUTPUT`. Several hold one
row per filter, so keep them out of git.

### Results

- **Shares:** `K_F` is a constant per factor times `GF` over the sampled volume, and the `K_F` total is the measured
  organic matter (r 0.97, median ratio 0.96). The largest source differs between `GF` and `K_F` on 40 of the 102 filters.
- **Uncertainties:** the public files label XRF uncertainty and detection limit ng/m³. The scatter of elements near zero
  fits µg/cm² of deposit instead, so the scripts multiply by 3.53 cm² and divide by the volume. SPARTAN should confirm this.
- **Number of factors:** Q for the well-measured species reaches its expected value at five factors. All five factors
  were matched in 100 of 100 bootstrap runs; with six, one factor was matched in only 67.
- **Five factors:** combustion (EC, OC, K) 42 % of PM2.5, sulfate 18 %, mineral dust 17 %, a Ca–Cl mixture 14 % and
  Zn–Pb 7 %. These names are labels for this fit.
- **Against the published factors:** combustion follows Charcoal (r 0.80), sulfate follows Fossil Fuel (r 0.84) and dust
  follows Sea Salt Mixed (r 0.81). Chemistry does not separate charcoal from wood burning.
- **Error model and species:** each factor keeps r of at least 0.95 with the base fit in 18 of 19 variants. Without
  EC and OC, combustion drops to 0.90.
- **Later filters:** profiles fixed before July 2024 reproduce a full refit of the next 75 filters with r 0.95 to 1.00,
  except dust (0.77). A random forest trained on the same contributions does worse for four of the five factors.
- **Drift:** Mn/Fe rises from about 0.03 to 0.06–0.08 from late 2025. In the committed reference, 28 sulfate and 36
  potassium values of July 2024 to May 2025 are older than the 4 December 2026 release, which raised them.
- **Other sites:** the Addis profiles fit 62 % of ETBI filters as well as they fit Addis filters, and at most 34 % at the
  other ten sites tested. Each site needs its own factors.

## `published_checks/`

Set `AETHMODULAR_PMF_PRIVATE` (shell or `.env`) to a folder outside the repository; the scripts refuse one inside it.
It holds `prep/<SITE>/`, made by `aeth pmf prepare` or by `01`, and receives `checks/`. The native FTIR tables come from
the laboratory's database export described in
[the network data notes](../../../../docs/spartan-network-data-pulls.md). Factor spectra and per-filter scores stay in
that folder. `AETHMODULAR_PMF_WORKERS` sets the number of processes (default 2).

| Script | What it does | Time |
|---|---|---|
| `01_prepare_sites.py RAW_DIR` | Prepares every site's native scans with the published settings | minutes per site |
| `02_recover_factors.py` | Finds the `K_F` constants and the factor spectra that the archived `GF` implies | seconds |
| `03_score_with_published_factors.py` | Scores filters with those factors fixed, in sample and in held-out blocks | seconds |
| `04_replicate.py` | Refits five factors from three random starts under five error models | 10 min |
| `05_compare_starts.py` | Compares eight random starts with a start at the published solution | 5 min |
| `06_score_network.py` | Scores every prepared site and lists how well the factors fit | 1 min |
| `07_check_against_chemistry.py` | Compares those scores with the public chemistry | seconds |
| `08_fit_each_site.py` | Fits each site's own three and five factors | 5 min |
| `09_check_against_dissertation.py` | Compares the recovered factors and seasonal shares with the figures of Anwar's published dissertation | seconds |
| `10_pretoria.py` | Fits two and seven factors at Pretoria, the dissertation's other site | 1 min |
| `11_epa_native_run.py RUN_DIR MODEL_NPZ` | Compares the official EPA PMF 5.0 run of 3 December 2026 with the published factors | seconds |
| `12_reproduce_102.py` | Refits only the published 2023 filters, to full convergence, with every candidate set of 12 blanks and both losses | 15 min on 4 cores |
| `13_blanks_loss_rotation.py quick`, then `refit` | Ranks every set of 12 blanks, then refits under both losses and small rotations (a stand-in for FPEAK) | 1 min, then hours |
| `14_every_blank_set.py` | Refits up to 50,388 sets with Rust on the CPU or either CUDA or PyTorch on the GPU. See [the guide](../../../../docs/pmf-every-blank-set-guide.md) | time the first parts on the target hardware |

### Results

- **The archive is consistent.** The archived `GF` and the recovered spectra explain the 101 usable spectra with an
  uncentred R² of 0.998. ETAD-0037-5 is left out because its archived scan is flat.
- **Fixed factors score filters well.** With blank-error weights, held-out blocks of dates give r 0.96, 0.98, 0.97, 0.99
  and 1.00 with the published `K_F`, in the published order, and the same largest source on 89 % of filters.
- **A refit does not return the same split.** All nine starts end within 0.21 % of the lowest objective, but wood burning
  ranges from 20 to 40 % of organic matter and charcoal from 25 to 36 %. Their sum is steadier, at 56 to 65 %.
  Across the 15 fits of `04`, the largest source matches the published one on 60 to 78 % of filters. Score new filters
  with the fixed factors instead of refitting.
- **Elsewhere the fit is a likeness, not a source.** The factors fit ETBI nearly as well as Addis. At every other site the
  site's own five factors fit much better.

- **The published figures confirm the recovery.** The five spectra printed in the
  [dissertation](https://escholarship.org/uc/item/0nm8n2xr) (Fig. 2.6) match the recovered ones with a cosine of 0.994 to
  1.000, and no factor matches another's spectrum better. The archived `K_F` gives its seasonal shares (Fig. S2.11) to
  within 2.3 percentage points. `dissertation_values.json` holds the values read from the figures.
- **The published source names are kept (decided 23 December 2026).** For the record, "sea salt mixed" has narrow bands near 3691, 3617, 3529, 3396 and 1621 cm⁻¹, where clay and gypsum
  absorb. It follows silicon (r 0.81) and the 3695 cm⁻¹ band (r 0.83), but not sodium (r 0.12). "Fossil fuel" has the
  ammonium bands near 3200 and 3040 cm⁻¹ and follows sulfate (r 0.87) and ammonium (r 0.82). The dissertation notes the links
  with dust and sulfur. The band assignments are ours and need a reference.
- **Pretoria: two groups come back, seven factors do not.** Two factors give a biomass share of organic matter of 45 %
  (dissertation 51 %), highest in winter and spring and lowest in summer, and the same from three starts. With seven factors
  it runs from 25 to 39 %. The spectra here start in April 2022 and the dissertation's in April 2021, so this is a check of
  the method, not a replication.

- **Refitting only the published filters reproduces the published factors (23 December 2026).** With blank set A, the robust loss and
  full convergence, all six random starts end in one solution. Against the published factors (n 101) r is 0.97 (sea salt mixed), 0.94
  (wood), 0.93 (charcoal), 0.98 (polluted marine) and 0.92 (fossil fuel). Shares of organic matter are 7, 28, 28, 11 and 26 %, against
  10, 25, 36, 12 and 17 % published. `13` then varies the three settings the paper leaves open:
  - **Closest match:** 9, 23, 37, 14 and 17 %, r 0.975 or higher for each factor, with the quadratic loss and a small rotation. It was picked
    from about 3,800 fits because it matches, so it shows that the published result can be reached, not which settings were used.
    28 of the 240 sets tested closely come nearly as close (misfit under 0.15).
  - **The 12 blanks decide the split.** All 50,388 sets of 12 of the 19 scanned blanks were ranked with the spectra held fixed.
    Blanks 0007, 0039 and 0119 are almost never in the best sets and 0023 always is. Over 80 random sets, without rotation, wood runs
    from 5 to 20 % with the quadratic loss and from 12 to 40 % with the robust one (5th to 95th percentile).
  - **A small rotation moves fossil fuel first, then wood and charcoal.** It costs 0.1 % of the objective and takes fossil fuel from
    18 to 16 %; at 0.5 % wood has gone from 17 to 24 % and charcoal from 40 to 33 % (medians of 240 sets).
  - **The quadratic loss has two answers.** For the 24 closest sets, six starts each: 91 of 144 starts give the published pattern, the
    rest give wood near 44 %, charcoal 24 % and almost no polluted marine. The two differ by at most 0.26 % in the objective, and the
    second is the lower one for 19 of the 24 sets. With the robust loss and a limit of four standard deviations of the blanks, 23 of
    24 starts (four sets) give the published pattern.
  - **Charcoal plus wood is steadier:** 53 to 58 % over the random sets with the quadratic loss (5th to 95th percentile) and 54 to 64 %
    with the robust one, against 61 % published. The second answer above puts it near 69 %.
  These numbers come from the development runs of `13` (one start for the 240 sets, two for the random ones). Its `quick` stage was rerun
  as committed; its `refit` stage, which uses three starts everywhere, was tested on one set only.
  The refits of `04` and `05` stopped at 1,500 and 2,500 iterations, which is too early: the split still moves by 10 points or more
  after that, so part of the spread they report is unfinished fitting.
- **The official EPA program gives the same answer as our Python one.** On 246 filters with five factors, each EPA factor follows
  its Python PMF partner with r 0.9996 or higher, and the three EPA starts agree. Against the published factors on the 102 shared
  filters, r is 0.94 (sea salt mixed), 0.54 (wood), 0.82 (charcoal), 0.91 (polluted marine) and 0.94 (fossil fuel). Charcoal plus
  wood is 59.5 % of organic matter against 60.6 % published (R² 0.91 filter by filter), but EPA puts 55 % in charcoal and 4 % in
  wood, where the published solution has 36 and 25 %. So the split does not depend on the program. The run used all 246 filters
  and other blank errors than the paper, so it does not test the published solution on its own data; `12` does.

### Partial refits with workflow 14 (24 December 2026)

The search uses every fourth wavenumber and compares starts and rotations with a misfit cutoff of 0.15.
On the first **504 shuffled sets** shared by all methods, 6 matched under quadratic loss, 32 under wide Huber,
and 0 under narrow Huber. All six quadratic matches were also wide-Huber matches. Of the 32 distinct candidates,
19 remained close under at least one of the tested methods when the 38 qualifying pairs were refitted on the full grid.

In an expanded **2,520-set quadratic run**, no unrotated start matched. Allowing rotations yielded 32 close sets
(1.27%). Of those, 22 remained close on all 1,591 wavenumbers. All 22 included blank 0023. This association is
exploratory. These runs overlap and their counts must not be added. Exhaustive three-method refitting remains in progress.

The [Rust solver](../../pmf_rust/README.md) and the original Torch path both agreed with `src/pmf/solver.py` on
the first shuffled set for all three objectives, iteration counts and a rotation. Those comparisons ran on CPU.
The [specialized CUDA engine](../../pmf_cuda/README.md) matched the Rust scores and convergence flags for
the second shuffled part on an A100, including all 46 full-grid rechecks. These data overlap the expanded run.

Neither the paper nor the dissertation says which 12 field blanks it used, or which FPEAK it chose. The dissertation adds that
570 solutions were compared: 4 to 13 factors, FPEAK from −1.8 to 1.8, and seeds 1, 10 and 100. The two blank sets here are
candidates, 24 filters apart.
