# Testing every set of 12 field blanks for the published Addis PMF

The published five-factor PMF takes its measurement error from 12 field blanks. Neither the paper nor the dissertation says which
12, whether robust fitting was on, or which FPEAK was chosen. There are 19 blanks with usable scans up to ETAD-0167, so there are
50,388 possible sets of 12. Every set was ranked with the published spectra held fixed, but only a few hundred were refitted
([results so far](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md)). This guide covers refitting all of them.

**What it can answer:** how many sets reach the published shares, which blanks those sets have in common, and how far the split
between wood and charcoal moves when only the blanks change.

**What it cannot answer:** which set was used. Many sets are likely to match. Only the author can say.

## What you need

| Item | Where it is |
|---|---|
| The notebook | [`PMF_Every_Blank_Set_Colab.ipynb`](../research/ftir_hips_chem/colab/PMF_Every_Blank_Set_Colab.ipynb) |
| `pmf_blank_sets_input.npz` (1.4 MB) | Not in this repository: it holds laboratory spectra. Make it as below, and do not share it |
| Google Colab with a GPU | Colab Pro is enough |

To make the input file on a machine with the prepared spectra (`AETHMODULAR_PMF_PRIVATE`, see `checks_common.py`; `02` and `12` need
their inputs there too):

```bash
uv run python research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/14_every_blank_set.py bundle ~/pmf_blank_sets_input.npz
```

## Run it in Colab

1. Open the notebook in Colab (**File → Open notebook → GitHub**, then `ahzs645/aethmodular`).
2. **Runtime → Change runtime type** and choose a GPU.
3. **Runtime → Run all**. Allow access to Drive, and choose `pmf_blank_sets_input.npz` when asked. It is kept in the Drive folder
   **Addis PMF every blank set**, so it is asked for only once.
4. Leave the tab open. After each part it prints how long is left.
5. If Colab disconnects, choose **Run all** again. Finished parts are read from Drive and not repeated.

**Start small.** Set `parts` to 5 for the first run. The sets run in a random order, so 5 parts are a fair sample of 2,520 sets and
give the main percentages to within about 2 points. Set it to 100 later: the 5 finished parts are kept.

**Time.** It has not been timed on a GPU. An estimate from the number of calculations is half a day for all three fits on a T4, with
`standard` the shortest and `robust` the longest. Go by the time the notebook prints. On an ordinary processor it would take weeks.

## What it runs

Each set is fitted three ways, from three random starts (seeds 1, 10 and 100), with five small rotations from each start:

| Name | Loss | Note |
|---|---|---|
| `standard` | Quadratic | Robust mode off. The closest match so far |
| `robust_wide` | Huber, limit of 4 standard deviations of the blanks | The most repeatable so far |
| `robust` | Huber, limit of 4 standard errors | The limit of EPA PMF's robust mode, with the paper's error |

`push` is the size of the rotation. It stands in for FPEAK but is **not** an FPEAK value.

The calculation is [`14_every_blank_set.py`](../research/ftir_hips_chem/workflows/pmf_exploratory/published_checks/14_every_blank_set.py).
Its `check` stage fits one set with it and with `src/pmf/solver.py`, and stops if they differ. On 23 December 2026 the two agreed in
the objective to 1 part in 10¹⁴, in the number of steps and in the effect of a rotation, for all three fits. It also returned the
known closest set with the same misfit (0.119). That was on a processor, not a GPU, so let the notebook's own check finish.

## Read the report

`report.md`, the tables and two graphs are saved in **Addis PMF every blank set / results**.

| Part of the report | How to read it |
|---|---|
| How many sets reach the published result | **Few sets (under about 1 %):** the blanks are nearly pinned down, and the list of closest sets is worth sending to the author. **Many sets:** the published result does not depend on one lucky choice, but the blanks cannot be identified |
| "best start" against "any start" | A large gap means that the published pattern is a second answer, not the one with the lowest objective |
| The split over all sets | The range that comes from the choice of blanks alone. If wood and charcoal are wide and their sum is narrow, report the sum |
| Blanks in the sets that match closely | A blank near 1 is probably needed; near 0, probably not used; near 0.63, no information |
| Twelve blanks in a row | The most natural choices. If one of them matches, it is the first to ask about |
| `closest_50_all_wavenumbers.csv` | The closest sets on the full spectra. A set whose misfit rises a lot did not hold up |

A close match is a misfit under 0.15: the relative distance to the published contributions over all filters and factors.

**After the run:** add the date, the number of sets and the main percentages to the results in the
[PMF scripts' README](../research/ftir_hips_chem/workflows/pmf_exploratory/README.md). The numbers in `report.md`, `counts.csv`,
`shares.csv` and `blanks_held.csv` are summaries and can be committed. Keep the input file out of the repository.
