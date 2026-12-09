# marimo notebooks

Reactive notebooks ([marimo](https://github.com/marimo-team/marimo)) with widgets from
[wigglystuff](https://github.com/koaning/wigglystuff). They are plain `.py` files, so they diff and review
like code. Each one reads only committed gallery data (`gallery/app/public/data/`) and the pipeline's own
modules (`scripts/`), so it runs anywhere the repo is.

| Notebook | What it shows |
|---|---|
| `hips_equations.py` | The HIPS equations as a graph (`FormulaDAG`): arrows from the formula that makes a quantity to every place it is used. Drag τ∞, α, Fabs, V, A or MAC and every value downstream follows. Each value is computed by `hips_loading.py` / `reference_closure.py`, and the Addis Deming fits below the graph re-run from the dragged τ∞. |
| `filter_pairplot.py` | The multi-site filter chemistry as a brushable scatterplot matrix (`PairPlot`). Box or lasso in any cell, Keep or Exclude to filter, and the per-site summary and filter table follow the selection. |

## Run

```bash
uv sync --python 3.13 --extra vibes --group marimo
```

```bash
uv run marimo edit research/ftir_hips_chem/marimo/hips_equations.py
```

`marimo run …` opens the same file as an app with the code hidden. Use `marimo edit --sandbox …` to install
the packages listed in the file's own `# /// script` header into a throwaway environment instead.

## In the browser, without Python (molab / WebAssembly)

The repo is public, so molab opens any of these from GitHub and runs it in the browser through Pyodide:

```
https://molab.marimo.io/github/ahzs645/aethmodular/blob/main/research/ftir_hips_chem/marimo/hips_equations.py/wasm
https://molab.marimo.io/github/ahzs645/aethmodular/blob/main/research/ftir_hips_chem/marimo/filter_pairplot.py/wasm
```

Replace `main` with a branch name to open that branch's version of the notebook. Outside the repo, the
notebooks fetch their data and the three pipeline modules (`hips_loading`, `reference_closure`,
`pls_transfer`) from `raw.githubusercontent.com`. They take the branch from the notebook's own location
when they can read it, and otherwise from `main`. To build a static copy to host yourself:

```bash
uv run marimo export html-wasm research/ftir_hips_chem/marimo/hips_equations.py -o build/hips_equations --mode run
```

## Tests

`tests/test_marimo_notebooks.py` runs both notebooks headless. It checks the following:

- The graph's values equal `hips_loading`'s.
- The relations written between the equations hold: the early bend equals the thickness variance, there is a pixelation limit, and White's Eq. 15 inverts.
- The notebook's Addis fits reproduce `hips_linearise/linearise.json`.
- A box selection with Keep gives the same rows as the matching pandas filter.

CI installs the `marimo` group in `main-checks.yml`.

A note on `PairPlot` (wigglystuff 0.6.3): when you pass a DataFrame together with an array `color`, also pass
`columns=`. Without it the widget compares each column name to the colour array and raises an error.
