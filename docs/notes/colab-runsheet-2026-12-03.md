# Colab run sheet: the 3 December checks that need Drive (3 December 2026)

For an agent with the Google Colab CLI (`google-colab-cli`). Everything that could run on committed data already ran
([hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md)). What is left needs the research Drive. Run Part 1
first and send back its tarball. Part 2 is the batched data change from [decision-backlog-2026-12-03.md](decision-backlog-2026-12-03.md), group A.

Two things need a person: the Colab sign-in (a URL to approve, then a code to paste back), and the Drive consent page
(`colab drivemount` prints a URL; approve it with the same Google account, within 10 minutes).

## Part 1: the science checks (about 20 to 30 minutes)

Run from your local clone of the repository, on branch `claude/magical-thompson-wdu56j` (it holds the scripts). The repository is
private, so it goes up as an archive instead of a `git clone` on the runtime (no token on the VM).

1. Install the CLI (Linux or macOS):

```bash
uv tool install google-colab-cli
```

2. Start a CPU session (the first command opens the sign-in):

```bash
colab new -s aeth
```

3. Mount Drive on it (prints a consent URL; approve it):

```bash
colab drivemount -s aeth
```

4. Package the branch and send it up:

```bash
git fetch origin claude/magical-thompson-wdu56j && git archive --format=tar.gz -o /tmp/aethmodular.tgz FETCH_HEAD
```

```bash
colab upload -s aeth /tmp/aethmodular.tgz /content/aethmodular.tgz
```

```bash
echo '!mkdir -p /content/aethmodular && tar -xzf /content/aethmodular.tgz -C /content/aethmodular' | colab exec -s aeth
```

5. Run the checks (no idle limit: the minute CSVs take a few minutes each to read):

```bash
echo '!bash /content/aethmodular/research/improve_hips_offset/colab_run_20261203.sh' | colab exec -s aeth --timeout 0
```

6. Bring the results back and stop the VM:

```bash
colab download -s aeth /content/out_20261203.tgz ./out_20261203.tgz
```

```bash
colab stop -s aeth
```

What the run does ([`colab_run_20261203.sh`](../../research/improve_hips_offset/colab_run_20261203.sh)): `uv sync --extra vibes`;
`aeth gallery rebuild --only aeth-loading-k spartan-curve hips-ceiling-evidence` (rebuilds the minute-window aethalometer export
from `Aethalometry Data/Raw/Jacros_MA350_1-min_2022-2024_Cleaned.csv`); `ceiling_season_test_20261203.py --minute`; and
`beijing_hips_lots_20261203.py` against the SPARTAN HIPS bundle.

If step 3 of the log says `missing: Drive: …`, the Drive layout differs from the Mac's. Find the folder (`colab ls -s aeth
"/content/drive/MyDrive"`), then rerun step 5 with the right root, for example
`echo '!AETHMODULAR_DRIVE_ROOT="/content/drive/MyDrive/<folder>" bash /content/aethmodular/research/improve_hips_offset/colab_run_20261203.sh' | colab exec -s aeth --timeout 0`.
Do the same with `AETHMODULAR_SPARTAN_HIPS_BUNDLE` if step 5 of the log says SKIPPED (the folder is named
`spartan_hips_network_20261019_*`).

**What to read in the results, and what each outcome means**

| Output | Outcome | Meaning |
|---|---|---|
| `ceiling_season_test.txt`, line `B  Addis, minute windows` | "a per season" τ∞ within about 0.2 of "one a" (pickle: 1.85 → 1.92) | The 3 Dec position holds on verified windows. **Run on 23 December 2026: 1.90 → 1.96. Done** |
| same | "a per season" rises to 2.6 or more | The season effect is partly real absorption. Widen the sensitivity to 1.9 to 3.0 and say so |
| `beijing_hips_lots.txt`, `hips_on_field_blanks` | CHTS blank median well above the network's | A blank offset flattens Beijing's HIPS; report it to SPARTAN |
| same, `lots.ratio_spread_between_lots` | above about 1.2 on light filters | A lot step reads as a bend at Beijing; report it |
| either Beijing check unremarkable | | Beijing stays "site composition, not loading" |

The Beijing rows were run on 23 December 2026 and are unremarkable (result in
[hips-ceiling-position-2026-12-03.md](hips-ceiling-position-2026-12-03.md), section C). The minute-window row was run the same day (1.90 → 1.96).

Send back `out_20261203.tgz`; its `run.log` has everything printed.

## Part 2: the batched data change (decision backlog, group A)

One agent task on the Mac or on Colab with Drive, as a commit on a new branch. These change Addis numbers across the gallery,
so they go together and the exports are rebuilt once. Each item has its reason; keep the reasons in the code.

1. **Exclusions** (`research/ftir_hips_chem/scripts/outliers.py`, then `aeth gallery rebuild --only exclusion-flags focus-filters`
   and the steps `aeth gallery plan` lists after them): add ETAD-0158 with reason "documented large hole in the filter (laboratory
   memo, Python PMF data_review)".
2. **ETAD spectra**: drop SampleAnalysisId 1626 (ETAD-0139-3, flat failed acquisition); average a filter's repeat scans (22 filters,
   one vote each). Readers: `research/ftir_hips_chem/scripts/vibes_comparison.py`, `spectral_response_screen.py`,
   `gallery/data/export_baseline_lab.py`. Regenerate notebooks 07, 09, 10, 12 and 15 in `research/ftir_ec_calibration_2026_06_25`
   and the gallery checks against their saved numbers.
3. **Flat network scans**: drop scans spanning < 0.05 absorbance before network EC is read (list: `flat_scans` in
   `docs/vibes-rank-check-2026-11-10.json`).
4. **PM2.5 on ETAD-0094 to 0104**: find which SPARTAN release each side read; keep the newer one; note it in the export.
5. Check: `uv run aeth gallery check --profile public` and `uv run aeth check` pass; open-items updated.

## Part 3: smaller follow-ups (any time)

6. **Deposit area**: read IMPROVE TI 276C v5.5 (QA/QC of loaded filters using HIPS) for the deposit area; if 3.53 cm², set
   `IMPROVE_DEPOSIT_AREA_CM2 = 3.53` and regenerate the six notebooks that use 3.5 (list in docs/cleanup-history.md, "Other fixes").
7. **VIBES v2 as default**: point `export_baseline_ftir_ec.py` and the SPARTAN pages at `network_baselines_v2_20261103`; rerun
   season composition and fingerprint grouping on v2; cut a data release (`gallery/share/publish_pages.py`, from a machine with a
   release-upload token).
8. **Exports listed in open-items**: ftir_36's per-filter di-PLS predictions (`locked_target_predictions.csv`); the envelope export
   with `filters.json`'s exclusions; the later Addis and Bishoftu filter rows with a Bishoftu calendar.

Not for Colab: the native EPA PMF run needs Windows with the EPA runtime (open-items, PMF gate 1).
