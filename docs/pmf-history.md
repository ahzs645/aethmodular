# PMF history

Earlier runs and the recovery of the code. Kept as a record: counts and test totals are those of the day and are not
current validation. Use the [workflow](pmf-workflow.md) for commands and the [study record](pmf-study-2026-12-24.md) for results.
Exact file hashes are in [pmf-recovered-source-hashes.json](pmf-recovered-source-hashes.json) and the tested packages in
[pmf-tested-environment.json](pmf-tested-environment.json).

## Where the code came from

The solver and its support code were recovered from the private archive of the first Addis work.

- `src/pmf/solver.py` is byte-identical to the archived `src/python_pmf/solver.py`, SHA-256
  `1b8225871bcf976f873371f525c6ea7bee61a6a962f262fe541777188db0f328`.
- `src/pmf/uncertainty.py` is from the same archive. The wrapper around it picks converged starts and keeps capped ones.
- `src/pmf/vendor/airspec_baseline.py` keeps the archived AIRSpec code with its GPL-3.0 license.
- `src/pmf/vendor/esat_source/` keeps the selected ESAT files with their Apache-2.0 license. `PINNED_SOURCES.json`
  records commit and checksums. Local repairs are in `esat_backend.py`.
- The native ME-2 driver from PR #13 stays at its original path and is pinned by Git blob. EPA's executables, scripts and key are not republished.

Intake, preparation, reports, adapters and tests were new. An early claim of 177 passing tests was never adopted.

## 31 October 2026: first executed validation

- Solver checks against SciPy and analytical cases passed: weighting, Huber loss, signed data, gradients, projection,
  seeds, resampling. The focused suite had 71 tests.
- Raw preparation:

| Site | Filters | Eligible | Held | Excluded | Blanks | Channels |
|---|---:|---:|---:|---:|---:|---:|
| Addis Ababa | 296 | 246 | 6 | 7 | 37 | 1,771 |
| Bishoftu | 72 | 53 | 10 | 0 | 9 | 1,600 |

  Later work has 245 Addis filters, because the flat scan is now excluded. The two grids are explained under
  [channel counts](pmf-workflow.md#channel-counts).
- Quadratic and Huber five-factor fits of all Addis filters, the 102 of 2023 and Bishoftu converged for seeds 1 and 10
  (12 fits). A projection of the same filters was an operational check, not a held-out test.
- ESAT ran for real. The stock signed path fails on a keyword mismatch. The local repair gives finite results but stayed capped at 6,000
  iterations. The nonnegative path on EPA's St. Louis data stopped by its own rule and failed the extra stationarity check.
- Native EPA PMF ran 12 public and synthetic fits on Windows CI (commit `60ee83833571d6adad0a0c1f8e872cdbd63490de`, run `41187638735`,
  artifact `13037273109`, SHA-256 `d2c103af7636f8491e2ab8f3082687f372265eaa8aee8647f6dc37e359454894`). Inputs, logs, factors and Q
  were rechecked. The case with 246 rows was synthetic, not Addis data.

## 5 November 2026: integration on main

The unpublished code was recovered from its release archive (SHA-256
`46ff0d998747c88e28648a583907653162039b34c09c70166bd6170dbe26f51e`) and put on `main` at `33d0eb52ba49814f8971c86037fc25eb6e3d7879`.

- Pipeline names that could escape the output folder, empty pipelines and unknown operations are rejected before anything is written.
- Imported EPA robust runs keep their loss and cannot enter a quadratic projection.
- 105 focused tests, scoped ruff, compilation and both help entry points passed on Linux with Python 3.12.
- Raw preparation gave the October counts again. Four seed-1 fits converged, with scaled RMSE 5.91 and 6.34 for Addis and 4.57 and 4.91 for
  Bishoftu (quadratic and Huber). Residuals this large relative to blank scatter still ask for a baseline and uncertainty review.

## December 2026

- **3 December.** The official EPA PMF 5.0 runtime ran on the Addis data: 246 filters, 1,591 channels, three converged
  starts. Details are in [open items](open-items.md#run-the-merged-pmf-workflow-on-the-private-data-before-using-its-results-8-nov-2026).
- **23 December.** The published factor spectra were confirmed against the dissertation, and the published names kept.
- **24 December.** The search over all blank sets finished, with the network and time-window studies and their review. New batches got one command.

## Release gates

| Gate | State on 24 December 2026 |
|---|---|
| Native EPA run on private data | Done for Addis, open for Bishoftu |
| Signed ESAT | Not qualified. The repaired path allows negative contributions |
| Uncertainty from laboratory batches, large signed residuals | Open |
| Missing dates, volumes and field blanks | 320 filters held in the network, 283 for a date or volume |
| Factor count, rotation, stable matching | Open. Wood and charcoal are not separated reliably |
| Source evidence and mass for new factors | Open. The rule for the mass coefficients is in the [workflow](pmf-workflow.md#when-the-mass-coefficients-may-be-used) |
