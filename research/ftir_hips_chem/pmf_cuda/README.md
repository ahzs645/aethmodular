# Addis PMF on an NVIDIA A100

Workflow 14 tests all 50,388 choices of 12 blanks from 19. The CUDA backend fits the 101 filters
on 398 wavenumbers and rechecks every qualifying set and method pair on all 1,591 wavenumbers.
The second stage cannot estimate the match rate among pairs excluded by the first stage.
See the [analysis guide](../../../docs/pmf-workflow.md#refit-every-set-of-12-field-blanks) for interpretation, the CPU
and browser options, and the checkpoint format.

## Real-input benchmark

One Hugging Face Jobs A100-SXM4-80GB ran the second shuffled part, with 504 sets and three
methods. Each method used seeds 1, 10 and 100 and six states per seed. Each full-grid recheck
repeated all starts and rotations. A pair qualifies if the best misfit is below 0.15.

| Method | 398 channels, 504 sets | Qualifying pairs | 1,591 channels, qualifying pairs only | Still close |
|---|---:|---:|---:|---:|
| Quadratic | 4.32 s | 11 | 2.97 s | 7 |
| Wide Huber | 8.63 s | 34 | 10.73 s | 28 |
| Narrow Huber | 11.48 s | 1 | 12.69 s | 1 |
| **Total including setup and checkpoint I/O** | **26.78 s** | **46** | **28.27 s** | **36** |

The CPU generated the starts, matched profiles and calculated the scores. Method times include these steps,
data transfers, the fit and five successive rotations. The two totals include 2.07 s and 1.63 s of CUDA
setup respectively. They exclude queueing, environment installation, the independent reference check
and report generation. The batch contained 39 distinct qualifying sets and 30 distinct confirmed sets.

All 28,044 state score records and rotation increases agreed with Rust at the saved float32 precision.
The maximum relative difference in initial objective was 6.89 × 10⁻¹⁵ or less. Iteration counts, convergence
flags and candidate membership matched. Eight of the 4,536 initial fits and one of the 138 full-grid fits
hit the 10,000-iteration cap. All qualifying best fits converged. A second pass left all six checkpoints
unchanged. Agreement checks the implementation. It cannot establish which settings the original study used.

### Planning a complete run

Allow **about 41 minutes** to screen all 151,164 set and method pairs. This scales the measured time
after setup by 50,388 / 504 and charges setup once. The final part contains 492 sets.

The full-grid stage groups candidates by method within each part. A single slow fit can occupy a GPU
launch almost as long as a larger batch. For the first five parts checked on CPU, quadratic and wide
Huber qualified in all five and narrow Huber qualified in one. At that frequency, rechecking takes about
**28 more minutes**. Repeating the measured mix in all 100 parts gives **44 more minutes**.
These are scenarios from a single timed GPU part. Actual duration depends on convergence, candidate counts,
hardware and storage speed. The two-stage estimate is **69–86 minutes**, or roughly **$2.88–$3.58**
at the [listed A100 Jobs rate](https://huggingface.co/docs/hub/jobs-pricing) before overhead.
Allow time for installation, preflight, report generation and mounted storage. Inspect the live estimates
after a few parts. The runner estimates screening time separately from confirmation.

## Run on a Linux GPU

Use an NVIDIA driver compatible with the CUDA 12.6 runtime compiler. The tested machine has 80 GB
of device memory. The full-grid kernel needs about 83 KiB of shared memory per block. The runner
checks the device limit. Use Rust for confirmation if the GPU lacks enough per-block memory.
Keep the input and output directory outside the repository and private.

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, run a pilot and then resume.

```bash
gpu=research/ftir_hips_chem/pmf_cuda
input="$HOME/pmf_blank_sets_input.npz"
out="$HOME/pmf-results"
uv run --no-project --python 3.11 --with-requirements "$gpu/requirements.txt" bash "$gpu/run.sh" "$input" "$out" 1
uv run --no-project --python 3.11 --with-requirements "$gpu/requirements.txt" bash "$gpu/run.sh" "$input" "$out" 100
```

Each invocation runs the independent numerical check, screens through the requested part, prints coverage,
writes the report and runs `confirm --all-close`. Check for **50,388 shared sets** and inspect capped starts,
`report.md` and `all_close_all_wavenumbers.csv`. The last file is produced when there are qualifying pairs.
The runner checks the input hash and model settings and validates each completed part on restart.
Use the same bundle, including its identifiers, when switching engines. Use only one writer per output folder.

## Run with Hugging Face Jobs

Use a published checkout of this repository and a Hugging Face account with Jobs and private bucket access.
The launcher fetches the public code at your checked-out commit. It passes no access token to the container.
Store the laboratory input in an approved **private** bucket. This is a separate upload from a benchmark
and persists after a job ends. Skip creation and upload when reusing the same bucket and input.

```bash
gpu=research/ftir_hips_chem/pmf_cuda
bucket=YOUR_ACCOUNT/pmf-private
uvx --from huggingface-hub==2.8.0 hf auth login
uvx --from huggingface-hub==2.8.0 hf buckets create "$bucket" --private
uvx --from huggingface-hub==2.8.0 hf buckets cp "$HOME/pmf_blank_sets_input.npz" "hf://buckets/$bucket/pmf_blank_sets_input.npz"
bash "$gpu/hf_job.sh" "$bucket" 100
```

The last line previews the configuration without submitting a job. Only `--submit` starts paid work.
Run the pilot first. Wait for completion and check the files under `results/` before submitting the remainder.

```bash
bash "$gpu/hf_job.sh" "$bucket" 1 --submit
```

```bash
bash "$gpu/hf_job.sh" "$bucket" 100 --submit
```

The pilot uses a ten-minute limit. The full job uses a two-hour limit and one attempt. A timeout leaves
completed parts in the bucket. After the job stops, rerun with the same bucket to resume. Copy results
to a private local folder after completion.

```bash
uvx --from huggingface-hub==2.8.0 hf buckets sync "hf://buckets/$bucket/results" "$HOME/pmf-results"
```

## Kernel and tests

Select `--engine cuda` in [workflow 14](../workflows/pmf_exploratory/published_checks/14_every_blank_set.py).
The optional backend compiles one FP64 kernel per grid with NVRTC. It uses the CUDA driver directly.
One 128-thread block owns one set and seed. The solver preserves the previous contributions for both
Huber updates, 12 coordinate sweeps, the projected-gradient stopping test and the five chained rotations.
The host batches cosine matching and correlations and runs SciPy NNLS per state. It imports the Rust
wrapper's NumPy matching function. The GPU runner requires neither a Rust build nor PyTorch.

The CPU tests exercise scoring, zero columns, memory layouts, seed ordering and a simulated 100-part
schedule. With the repository environment and Rust toolchain installed, the optional on-device tests
compare synthetic data against the native Rust solver on both grids.

```bash
uv run --locked --extra vibes pytest -q tests/test_pmf_blank_sets.py
AETH_TEST_CUDA=1 uv run --locked --extra vibes --with nvidia-cuda-nvrtc-cu12==12.6.85 pytest -q tests/test_pmf_blank_sets.py -k cuda
```
