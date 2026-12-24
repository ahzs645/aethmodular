# Testing every set of 12 field blanks for the Addis PMF

The 2023 analysis used 12 field blanks to estimate measurement error. The 19 usable scans through ETAD-0167 give
50,388 possible choices. The paper and dissertation leave the individual blanks, robust setting and FPEAK unresolved.
Refitting measures how often the archived source contributions can be reproduced and how far the wood and charcoal
shares move. A close match cannot identify the original settings.

The earlier fixed-spectrum ranking covered all 50,388 sets. The [refit results](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md)
are still partial. Use the [specialized CUDA engine](../research/ftir_hips_chem/pmf_cuda/README.md) for an A100,
**native Rust** on CPU, **PyTorch** on other GPUs, or the
[local WebAssembly explorer](../research/ftir_hips_chem/pmf_rust/README.md) to inspect individual sets.

## Use the private input

Keep `pmf_blank_sets_input.npz`, checkpoints, exported tables and the generated explorer outside the checkout.
The input contains laboratory spectra. If you already have the bundle, use the same file throughout.
On a machine with the prepared spectra, `AETHMODULAR_PMF_PRIVATE` and the prerequisites for checks 02 and 12,
you can generate it with the `bundle` stage below.

## Run on an A100

The [GPU guide](../research/ftir_hips_chem/pmf_cuda/README.md) includes a Hugging Face Jobs launcher,
a private storage setup and measured timings. The second shuffled part of 504 sets took 26.78 seconds
to screen and 28.27 seconds to recheck all 46 qualifying pairs, including compilation for each stage.
Allow roughly 69–86 minutes of processing for the two stages over 100 parts on similar hardware.
The number of qualifying pairs, convergence and storage latency can change that estimate.

For a Linux A100 with the repository environment, run from the repository root. Use a private output folder.

```bash
gpu=research/ftir_hips_chem/pmf_cuda
input="$HOME/pmf_blank_sets_input.npz"
out="$HOME/pmf-results"
uv run --locked --extra vibes --with nvidia-cuda-nvrtc-cu12==12.6.85 bash "$gpu/run.sh" "$input" "$out" 100
```

The last argument is the final part number. Use 1 for a pilot, then 100 to resume through the last part.
The runner checks the solver, screens all three methods, generates a report and confirms all qualifying pairs.

## Run on a CPU

From the repository root, use a recent stable Rust toolchain (1.87 or later) with Cargo and the repository's Python environment.

```bash
uv sync --locked --python 3.13 --extra vibes
script=research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/14_every_blank_set.py
crate=research/ftir_hips_chem/pmf_rust
input="$HOME/pmf_blank_sets_input.npz"
out="$HOME/addis-pmf/results"
# Only when preparing a new bundle from the original private spectra
# uv run --no-sync python "$script" bundle "$input"

RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --manifest-path "$crate/Cargo.toml"
uv run --no-sync python "$script" check "$input" --engine rust
uv run --no-sync python -u "$script" run "$input" "$out" --engine rust --jobs 4 --parts 5
uv run --no-sync python "$script" status "$input" "$out"
uv run --no-sync python "$script" report "$input" "$out"
```

The check compares an initial fit and a rotation against `src/pmf/solver.py` under all three losses.
Investigate a mismatch before running the search. Use as many workers as your CPU allocation allows.
The first five parts cover 2,520 sets per method. Evaluate convergence and timings there, then finish in the same folder.

```bash
uv run --no-sync python -u "$script" run "$input" "$out" --engine rust --jobs 4 --parts 100
uv run --no-sync python "$script" status "$input" "$out"
uv run --no-sync python "$script" report "$input" "$out"
uv run --no-sync python -u "$script" confirm "$input" "$out" --engine rust --jobs 4 --all-close
```

### Resume and distribute work

- Reissue the same command after interruption. Rust saves every 24 sets by default. PyTorch and CUDA default to one part for screening.
  Use a smaller `--save-every` if GPU memory is limited. A saved partial batch contributes to progress only.
- The fixed shuffle uses seed 12. Each method has 99 parts of 504 and a final part of 492. The runner cycles through
  methods within each part. `--settings standard robust_wide` restricts a run. The report includes all available methods.
- For separate jobs assign **disjoint** ranges, e.g. `--first-part 6 --parts 20` and `--first-part 21 --parts 40`.
  Both endpoints are inclusive. The on-disk file for part 6 is `005.npz`. Initialize the folder once before parallel runs.
  Never have two writers for the same method and part. Generate one report when the writers finish.
- Keep `run.json` with the entire results folder when moving between machines. It binds the input file hash and model settings.
  Existing files must pass checks on order, fields, shapes, values and shares. For original notebook files that predate the
  manifest, independently verify the input and protocol first, then run `status` once with `--adopt-legacy`.
  This associates the files with the supplied input. It cannot recover their provenance.
- Completion requires `status` with **all three** default settings to show 50,388 shared sets and no pending work.
  Inspect capped starts separately. Runtime estimates use measured time per method in the current session and can change.

## Run in Colab

Open [PMF_Every_Blank_Set_Colab.ipynb](../research/ftir_hips_chem/colab/PMF_Every_Blank_Set_Colab.ipynb)
via **File → Open notebook → GitHub** in Colab. Use this option only when your data permissions allow Drive storage.
Select an A100 and choose `cuda` for the specialized engine. Auto uses PyTorch on a GPU. A CPU runtime needs stable Rust for the automatic backend.
Choose 5 parts for a pilot or 100 to finish. **Run all** prompts for Drive access and the input once.
The working folder is **MyDrive / Addis PMF every blank set**. On reconnect, run all again.
For the full two-stage protocol select all methods, 100 parts and `all_close` in step 5. Always run the numerical check on the target runtime.

## What is measured

Each set gets three starts (seeds 1, 10 and 100), each scored unrotated and after five successive small rotations.
The full search has 151,164 set and method pairs, 453,492 starts and 2,720,952 scored states.
`push` is a sensitivity parameter with no direct conversion to FPEAK.

| Method | Loss |
|---|---|
| `standard` | Quadratic |
| `robust_wide` | Huber at four blank standard deviations |
| `robust` | Huber at four standard errors of the 12 blanks |

A close match has relative distance **below 0.15** to the archived contributions across filters and sources.
The search uses 398 of 1,591 wavenumbers. Full-grid refitting uses all three starts again because initialization
depends on grid length. There are two ways to check candidates.

- `confirm` uses the latest report's 50 closest set and method pairs and writes `closest_50_all_wavenumbers.csv`.
- `confirm --all-close` checks **every** qualifying pair in completed parts. It saves work in `full_grid/` and
  writes `all_close_all_wavenumbers.csv`. Rerun after more parts finish. This can take much longer than the shortlist.

Both checks can show which candidates remain close. Neither establishes how many unselected sets might match on the full grid.

## Read the results

| Output | Interpretation |
|---|---|
| `report.md` | Shared coverage across all three methods and distinct matches within that intersection |
| `counts.csv` | Each method's own denominator, capped starts and close rates before and after allowing rotations |
| `shares.csv` | 5th percentile, median and 95th percentile of organic-matter shares from the lowest-objective unrotated start. Compare wood, charcoal and their sum |
| `blanks_held.csv` | Frequency of each blank among matches against 12/19 for a uniformly selected set. Enrichment is exploratory |
| Full-grid CSVs | Compare `misfit_every_fourth` with `misfit`, check convergence and count distinct sets separately from method pairs |

The report includes starts that reached the 10,000-iteration cap. Convergence flags apply to the initial fits.
Rotations use a fixed number of updates. Preserve these distinctions when reporting percentages or comparing algorithms.
