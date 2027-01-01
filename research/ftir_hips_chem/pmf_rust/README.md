# Five-source PMF in Rust

This crate implements the inner fit and rotation loop of [workflow 14](../workflows/pmf_exploratory/published_checks/14_every_blank_set.py).
The same dependency-free Rust source builds a native library and a WebAssembly module. It is specific to five factors,
signed observations and one positive uncertainty per wavenumber, shared by the filters.
The published analysis and the gallery keep their existing defaults.

For batch runs, use the [guide](../../../docs/pmf-workflow.md#refit-every-set-of-12-field-blanks). Python generates the starts, computes
standard errors, distributes independent sets across threads, matches factor profiles and scores the mass contributions.
NumPy, SciPy, pandas, Matplotlib and threadpoolctl come with the repository environment. PyTorch is optional for Rust.

## Build and test

Run at the repository root with stable Rust 1.87 or later. The native tuning flag produces a binary for this CPU.
Omit it if moving the library to a machine with a different instruction set.

```bash
crate=research/ftir_hips_chem/pmf_rust
cargo fmt --manifest-path "$crate/Cargo.toml" --check
cargo clippy --manifest-path "$crate/Cargo.toml" --locked --all-targets --all-features -- -D warnings
cargo test --manifest-path "$crate/Cargo.toml" --release --locked
cargo test --manifest-path "$crate/Cargo.toml" --release --locked --features dense
RUSTFLAGS="-C target-cpu=native" cargo build --manifest-path "$crate/Cargo.toml" --release --locked
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-cpu=native" uv run --no-sync pytest -q tests/test_pmf_blank_sets.py
```

The Python tests use synthetic observations. They compare against the repository solver, recompute the objective
from each returned reconstruction, check native and WebAssembly buffers, and simulate interruptions, disjoint work
and the full 100-part schedule. Native tests require Cargo. The WebAssembly comparison also needs Node and the Rust target.
Tests skip unavailable toolchains. Run the private-input `check` stage on the target machine before production use.

## Build the offline explorer

```bash
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" cargo build --manifest-path "$crate/Cargo.toml" \
  --release --locked --target wasm32-unknown-unknown
uv run --no-sync python "$crate/build_web.py" "$HOME/pmf_blank_sets_input.npz" "$HOME/Addis_PMF.html"
```

Open the generated file in a current Chromium-based browser. Select the matching input, pick twelve blanks,
a loss and the spectral grid, and run. The CSV includes all starts and rotations. Example 40725 was selected for agreement.
Use the randomized first set for a less selective example. If local-file browser policies block the page, serve a directory
containing only the generated HTML over loopback. Keep the NPZ outside the served folder.

This explorer expects the specific 101-filter, 19-blank archive with 1,591 wavenumbers and little-endian float64 arrays.
The build reads the ZIP layout and embeds the file digest, blank numbers, offsets, starts and compiled solver.
It omits spectra, calibrated contributions and result tables. Keep the generated page private with your results.
The browser verifies the local file, decompresses arrays and sends them to short-lived Web Workers.
Each worker owns its own WebAssembly instance and releases its buffers when terminated.
The page's content security policy disables network connections.

## Use in the gallery

`python "$crate/build_gallery.py"` builds the same module and installs it in `gallery/app/src/lib/pmf5` with a record of
its source. The gallery uses it to refit the three closest solutions from its public Addis scans, with no private input.

## Numerical contract

- Keep observations signed. Divide by the column error, enforce non-negative factors, normalize each profile and
  use 12 coordinate sweeps per block. Check progress every ten iterations, require stationarity and cap at 10,000.
- Each call receives a single start, then returns that base solution and five successive pushes. Each push consists
  of 60 transformations with four updates each. Sorting, clipping and update order affect this trajectory.
- The `pmf_fit` C ABI uses contiguous row-major float64 buffers. For `n` filters and `m` wavenumbers, X is
  `n × m`, U has length `m`, and G and H have shapes `6 × n × 5` and `6 × m × 5`. Initialize the first state
  in physical units and zero the remaining states. The output contains the initial iteration count, convergence
  flag and all six objectives. Limit zero selects quadratic loss. Other valid limits are positive Huber thresholds.
  The safe Rust entry point is `solve`. The Python loader checks shapes before calling the unsafe ABI.
- The Python backends share the contribution calibration and report format. Saved scores and percentage changes
  use float32 for compatibility with the original workflow. The kernel uses float64. Web scoring implements the
  five-variable non-negative fit locally, so compare within numerical tolerances.

## Performance and prior work

The kernel packs both matrix orientations once per start, vectorizes across independent rows and stores only the
15 distinct products of a five-factor Gram matrix. In Huber fits both blocks use weights from the same old residual.
The default path corrects a shared Gram matrix where weights change. The `dense` feature builds the weighted
matrix directly for comparison. Independent starts can run concurrently. The rotations of one start stay sequential.

An exploratory CPU comparison on AMD EPYC 9V74 covered three sets, 398 wavenumbers, all three methods and
162 scored states. The original Torch CPU batch took 163.76 seconds and the native prototype took 18.70 seconds
on one thread, an 8.76× speedup in this small test. Timings include initialization, rotations, assignment and scoring,
and exclude loading, compilation and checkpoint writes. Saved scores, iteration counts and flags agreed.
This test gives no GPU timing or end-to-end guarantee. Benchmark complete parts on each target CPU or GPU.

- [PyVibes](../../../docs/notes/vibes-rank-and-wasm-2026-11-10.md) illustrates the shared Rust and browser approach.
- [EPA ESAT](https://github.com/USEPA/ESAT/blob/main/rust/lib.rs) also implements source-apportionment updates in Rust.
- [Gillis and Glineur](https://arxiv.org/abs/1107.5194) discuss reuse of matrix products in alternating nonnegative updates.
