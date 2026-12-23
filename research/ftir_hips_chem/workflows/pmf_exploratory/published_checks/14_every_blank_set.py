"""Refit the published filters with every one of the 50,388 sets of 12 field blanks, under each loss and small rotations.

    python 14_every_blank_set.py bundle INPUT.npz           write the input (needs the private spectra, see checks_common.py)
    python 14_every_blank_set.py check  INPUT.npz           one set against src/pmf/solver.py; run this first (about 2 min)
    python 14_every_blank_set.py run    INPUT.npz OUT_DIR   every set; stop at any time, the same command goes on from there
    python 14_every_blank_set.py report INPUT.npz OUT_DIR   tables and figures from whatever has been run so far
    python 14_every_blank_set.py confirm INPUT.npz OUT_DIR  the 50 closest sets again, on every wavenumber instead of every fourth

Only `bundle` needs the rest of this folder. The others need numpy, scipy, pandas, matplotlib and torch, and use a GPU if there is
one. `13` does the same for 320 sets on ordinary processors; here thousands of fits run side by side. Each set gets three starts
(seeds 1, 10, 100) and, from each, five rotations. Sets run in a random order, so a part of the run is a fair sample of all.

Settings: `standard` is the quadratic loss, `robust` the Huber loss at 4 standard errors (the limit of EPA PMF's robust mode) and
`robust_wide` the same at 4 standard deviations of the blanks. `push` is the rotation of `13`, not an FPEAK value.
A close match shows settings that could have been used, not those that were.
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

LIMIT = {"standard": None, "robust_wide": 4 * 12**0.5, "robust": 4.0}
SEEDS = (1, 10, 100)
PUSH = (-0.0005, -0.001, -0.002, -0.003, -0.005)
CLOSE = 0.15  # misfit of a close match, as in 13
SOURCES = ("sea", "wood", "char", "marine", "fossil")
SCORES = ("misfit", "lowest_r", "lowest_cosine", *(f"share_{s}" for s in SOURCES))
PART = 504  # sets in one saved file


class Data:
    def __init__(self, path, step=4):
        with np.load(path) as z:
            self.X, self.F, self.blank = (z[k][:, ::step] for k in ("X", "F", "blank"))
            self.K, self.V, self.ids = z["K"], z["V"], z["ids"].astype(str)
        self.sets = np.array(list(itertools.combinations(range(len(self.ids)), 12)))
        self.order = np.random.default_rng(12).permutation(len(self.sets))

    def error(self, chosen):
        """Standard error of the 12 blanks of each set: sets x wavenumbers."""
        return self.blank[self.sets[chosen]].std(1, ddof=1) / 12**0.5

    def name(self, i):
        return " ".join(self.ids[k][5:9] for k in self.sets[i])


def device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def start(X, U, seed):
    """The random start of src/pmf/solver.py for one seed. G: sets x filters x 5, H: sets x wavenumbers x 5."""
    rng = np.random.default_rng(seed)
    h, g = rng.uniform(0.2, 1.8, (5, X.shape[1])), rng.uniform(0.2, 1.8, (len(X), 5))
    mean = np.maximum(X, 0).mean(0) / U
    H = h.T[None] * np.maximum(mean, np.maximum(mean.mean(1, keepdims=True), np.finfo(float).eps) * 0.01)[:, :, None] / 5
    return np.repeat(g[None], len(U), 0), H * U[:, :, None]


def sweep(rhs, gram, z, sweeps=12):
    """Non-negative coordinate descent. gram: sets x (1 or rows) x 5 x 5."""
    for _ in range(sweeps):
        for k in range(z.shape[-1]):
            den = gram[..., k, k]
            step = (rhs[..., k] - (gram[..., k, :] * z).sum(-1)) / den.where(den > 0, den.new_tensor(float("inf")))
            z[..., k] = (z[..., k] + step).clamp_(min=0)
    return z


def fit(X, U, G, H, limit, max_iter=10000, tol=1e-7, every=10):
    """The fit of src/pmf/solver.py, for many sets of errors at once. Returns G, H, objective, iterations, converged."""
    import torch

    size = len(U)
    W = 1 / U
    g, h = G.clone(), H * W[:, :, None]
    done = dict(G=G.clone(), H=H.clone(), q=X.new_zeros(size), it=torch.zeros(size, dtype=torch.long, device=X.device),
                ok=torch.zeros(size, dtype=torch.bool, device=X.device))  # fmt: skip
    at = torch.arange(size, device=X.device)
    a = X[None] * W[:, None, :] if limit else None
    total = (X**2 @ (W**2).T).sum(0) if not limit else None

    # The 15 different products of two factors, and where each stands in the 5 x 5 table.
    one, two = torch.triu_indices(5, 5, device=X.device)
    full = torch.zeros((5, 5), dtype=torch.long, device=X.device)
    full[one, two] = full[two, one] = torch.arange(15, device=X.device)

    def terms(g, h):
        """Weights at the present fit, and the objective."""
        if not limit:
            q = total - 2 * ((X @ (h * W[:, :, None])) * g).sum((1, 2)) + ((g.mT @ g) * (h.mT @ h)).sum((1, 2))
            return None, q
        r = (a - g @ h.mT).abs_()
        inside = r.clamp(max=limit)
        q = (inside * inside + 2 * limit * (r - inside)).sum((1, 2))
        return limit / r.clamp_(min=limit), q

    def for_g(w, h):
        if not limit:
            return X @ (h * W[:, :, None]), (h.mT @ h)[:, None]
        return (w * a) @ h, (w @ (h[..., one] * h[..., two]))[..., full]

    def for_h(w, g):
        if not limit:
            return (X.T @ g) * W[:, :, None], (g.mT @ g)[:, None]
        return (w * a).mT @ g, (w.mT @ (g[..., one] * g[..., two]))[..., full]

    w, last = terms(g, h)
    stable = torch.zeros(size, dtype=torch.long, device=X.device)
    for it in range(1, max_iter + 1):
        g = sweep(*for_g(w, h), g)
        h = sweep(*for_h(w, g), h)
        norm = h.norm(dim=1, keepdim=True)
        norm = norm.where(norm > 0, torch.ones_like(norm))
        h, g = h / norm, g * norm
        check = it % every == 0 or it == max_iter
        if limit or check:
            w, q = terms(g, h)
        if not check:
            continue
        drop = (last - q) / last.abs()
        stable = torch.where((drop >= -1e-10) & (drop < tol), stable + 1, 0)
        last = q
        finished = stable >= 3
        if finished.any():
            (bg, qg), (bh, qh) = for_g(w, h), for_h(w, g)
            slope_g, slope_h = (qg * g[..., None, :]).sum(-1) - bg, (qh * h[..., None, :]).sum(-1) - bh
            slope_g[(g == 0) & (slope_g > 0)] = 0
            slope_h[(h == 0) & (slope_h > 0)] = 0
            finished &= (((slope_g**2).sum((1, 2)) + (slope_h**2).sum((1, 2))) / ((bg**2).sum((1, 2)) + (bh**2).sum((1, 2)))).sqrt() <= 1e-5
        leave = finished if it < max_iter else torch.ones_like(finished)
        if not leave.any():
            continue
        out = at[leave]
        done["G"][out], done["H"][out], done["q"][out] = g[leave], h[leave] / W[leave][:, :, None], q[leave]
        done["it"][out], done["ok"][out] = it, finished[leave]
        stay = ~leave
        if not stay.any():
            break
        at, g, h, W, stable, last = at[stay], g[stay], h[stay], W[stay], stable[stay], last[stay]
        if limit:
            a, w = a[stay], w[stay]
        else:
            total = total[stay]
    # Largest factor first, as in solver.py. The order in which factors are updated has a small effect on a rotation.
    order = (done["G"].sum(1) * done["H"].sum(1)).argsort(dim=1, descending=True, stable=True)[:, None]
    G, H = (done[k].gather(2, order.expand_as(done[k])) for k in "GH")
    return G, H, done["q"], done["it"], done["ok"]


def rotated(X, U, G, H, limit, push, rounds=60):
    """G -> G T and H -> T^-1 H in small steps, each followed by four fitting iterations, as in 13."""
    import torch

    T = torch.eye(5, dtype=X.dtype, device=X.device)
    T = T + push * (1 - T)
    back = torch.linalg.inv(T).T
    for _ in range(rounds):
        s = G.mean(1, keepdim=True)
        s = s.where(s > 0, torch.ones_like(s))
        G, H, q, _, _ = fit(X, U, (G / s @ T).clamp(min=1e-9), ((H * s) @ back).clamp(min=1e-12), limit, max_iter=4, tol=1e-9)
    return G, H, q


def score(data, G, H):
    """Agreement with the archived contributions, as in 13. One row for each fit, in the order of SCORES."""
    import torch

    F = torch.as_tensor(data.F, dtype=H.dtype, device=H.device)
    cosine = torch.nan_to_num((F / F.norm(dim=1, keepdim=True)) @ (H / H.norm(dim=1, keepdim=True)))
    orders = torch.tensor(list(itertools.permutations(range(5))), device=H.device)
    each = cosine[:, torch.arange(5, device=H.device), orders]
    best = each.sum(2).argmax(1)
    column, lowest = orders[best].cpu().numpy(), each[torch.arange(len(best), device=H.device), best].amin(1).cpu().numpy()
    G, K, V, mass = G.cpu().numpy(), data.K, data.V, data.K.sum(1) * data.V
    lines = np.zeros((len(G), len(SCORES)), np.float32)
    for i, (g, c) in enumerate(zip(G, column)):
        M = g[:, c] * nnls(g[:, c], mass)[0] / V[:, None]
        r = [np.corrcoef(K[:, k], M[:, k])[0, 1] if M[:, k].std() > 0 else 0 for k in range(5)]
        lines[i] = [np.sqrt(((M - K) ** 2).sum() / (K**2).sum()), min(r), lowest[i], *(100 * M.sum(0) / M.sum())]
    return lines


def solve(data, chosen, setting, push=PUSH):
    """Every start and rotation of some sets. Arrays are sets x seeds x (no rotation, then each push)."""
    import torch

    limit, U = LIMIT[setting], data.error(chosen)
    starts = [start(data.X, U, s) for s in SEEDS]

    def tensor(z):
        return torch.as_tensor(z, dtype=torch.float64, device=device())

    def shape(z):
        return z.reshape(len(SEEDS), len(chosen), *z.shape[1:]).swapaxes(0, 1)

    X, U, G, H = tensor(data.X), tensor(np.tile(U, (len(SEEDS), 1))), *(tensor(np.concatenate(z)) for z in zip(*starts))
    G, H, q0, iterations, converged = fit(X, U, G, H, limit)
    scores, rise = [score(data, G, H)], [torch.zeros_like(q0)]
    for p in push:
        G, H, q = rotated(X, U, G, H, limit, p)
        scores.append(score(data, G, H))
        rise.append(100 * (q / q0 - 1))
    return dict(sets=np.asarray(chosen), objective=shape(q0.cpu().numpy()), iterations=shape(iterations.cpu().numpy()),
                converged=shape(converged.cpu().numpy()), rise=shape(torch.stack(rise, 1).cpu().numpy()).astype(np.float32),
                scores=shape(np.stack(scores, 1)))  # fmt: skip


def run(data, out, settings, most):
    parts = [data.order[i : i + PART] for i in range(0, len(data.order), PART)][:most]
    print(f"{len(data.sets)} sets, {len(data.X)} filters, {data.X.shape[1]} wavenumbers, on {device()}", flush=True)
    for setting in settings:
        (out / setting).mkdir(parents=True, exist_ok=True)
        todo = [k for k in range(len(parts)) if not (out / setting / f"{k:03d}.npz").exists()]
        print(f"{setting}: {len(parts) - len(todo)} of {len(parts)} parts were already done", flush=True)
        began = time.time()
        for i, k in enumerate(todo, 1):
            result = solve(data, parts[k], setting)
            new = out / setting / f"{k:03d}.tmp"
            with open(new, "wb") as f:
                np.savez_compressed(f, **result)
            new.rename(new.with_suffix(".npz"))
            each = (time.time() - began) / i
            print(f"{setting} part {k + 1}/{len(parts)}: {each / 60:.1f} min a part, about {each * (len(todo) - i) / 3600:.1f} h left "
                  f"for this setting; converged {result['converged'].mean():.0%}, closest misfit {result['scores'][..., 0].min():.3f}", flush=True)  # fmt: skip


def read(data, out, setting):
    """One line for each set, start and rotation."""
    files = sorted((out / setting).glob("*.npz"))
    if not files:
        return None
    parts = [dict(np.load(f)) for f in files]
    z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n, seeds, turns = z["rise"].shape

    def wide(v):
        return np.broadcast_to(v[..., None], (n, seeds, turns)).ravel()

    table = pd.DataFrame(z["scores"].reshape(-1, len(SCORES)), columns=list(SCORES))
    table.insert(0, "set", np.repeat(z["sets"], seeds * turns))
    table.insert(1, "setting", setting)
    table.insert(2, "seed", np.tile(np.repeat(SEEDS, turns), n))
    table.insert(3, "push", np.tile((0.0, *PUSH), n * seeds))
    table.insert(4, "rise", z["rise"].ravel())
    table.insert(5, "above_lowest", wide(100 * (z["objective"] / z["objective"].min(1, keepdims=True) - 1)))
    table.insert(6, "converged", wide(z["converged"]))
    table["biomass"] = table.share_wood + table.share_char
    return table


def markdown(table, digits=2):
    def show(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    lines = [list(map(str, table.columns)), ["---"] * table.shape[1], *([show(v) for v in row] for row in table.itertuples(index=False))]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def report(data, out):
    tables = {s: t for s in LIMIT if (t := read(data, out, s)) is not None}
    if not tables:
        raise SystemExit("Nothing has been run yet")
    published = dict(zip(SOURCES, 100 * data.K.sum(0) / data.K.sum()))
    published["biomass"] = published["wood"] + published["char"]
    member = np.zeros((len(data.sets), len(data.ids)), bool)
    np.put_along_axis(member, data.sets, True, 1)
    text = ["# Every set of 12 field blanks", "", f"{len(data.X)} filters. Shares are % of organic matter. A close match has a misfit under {CLOSE}: the relative distance",
            "to the published contributions. It shows settings that could have been used, not those that were.", ""]  # fmt: skip
    counts, shares, rows_, held, closest = [], [], [], {}, []
    for setting, t in tables.items():
        n = t.set.nunique()
        lowest = t[(t.push == 0) & (t.above_lowest == 0)].drop_duplicates("set")
        turned, still = (q.groupby("set").misfit.min() for q in (t, t[t.push == 0]))
        counts.append({"setting": setting, "sets run": n, "of": len(data.sets), "converged %": 100 * t.converged.mean(),
                       "close, best start, no rotation %": 100 * (lowest.misfit < CLOSE).mean(),
                       "close, any start, no rotation %": 100 * (still < CLOSE).mean(),
                       "close, any start or rotation %": 100 * (turned < CLOSE).mean(), "sets that match closely": int((turned < CLOSE).sum()),
                       "closest misfit": float(t.misfit.min())})  # fmt: skip
        for name in (*SOURCES, "biomass"):
            column = lowest[name if name == "biomass" else f"share_{name}"]
            low, middle, high = np.percentile(column, (5, 50, 95))
            shares.append({"setting": setting, "source": name, "published": published[name], "5th": low, "median": middle, "95th": high, "sets": n})
        near = turned.index[turned < CLOSE]
        if len(near):
            held[f"{setting} (n = {len(near)})"] = member[near].mean(0)
        inline = [i for i in turned.index if np.ptp(data.sets[i]) == 11]
        for i in inline:
            b = t[t.set == i].sort_values("misfit").iloc[0]
            rows_.append({"setting": setting, "first": data.ids[data.sets[i][0]][5:9], "last": data.ids[data.sets[i][-1]][5:9],
                          "misfit": float(b.misfit), "push": f"{b.push:g}", **{s: float(b[f"share_{s}"]) for s in SOURCES}})  # fmt: skip
        closest.append(t.loc[t.groupby("set").misfit.idxmin()].nsmallest(50, "misfit"))
    closest = pd.concat(closest).nsmallest(50, "misfit")
    closest.insert(1, "blanks", [data.name(i) for i in closest.set])
    counts, shares = pd.DataFrame(counts), pd.DataFrame(shares)
    held = pd.DataFrame(held, index=[i[5:9] for i in data.ids])
    text += ["## How many sets reach the published result", "", markdown(counts), "", "## The split over all sets", "",
             "The start with the lowest objective, without rotation: 5th percentile, median and 95th percentile.", "", markdown(shares, 1), ""]  # fmt: skip
    if len(held.columns):
        text += ["## Blanks in the sets that match closely", "", f"The share of those sets that holds each blank. By chance it would be {12 / len(data.ids):.2f}.", "",
                 markdown(held.reset_index(names="blank")), ""]  # fmt: skip
        held.to_csv(out / "blanks_held.csv")
    if rows_:
        text += ["## Twelve blanks in a row", "", "The most natural choices: 12 scanned blanks without a gap. The closest fit of each.", "",
                 markdown(pd.DataFrame(rows_).sort_values("misfit")), ""]  # fmt: skip
    top = closest.head(20)[["blanks", "setting", "seed", "push", "rise", "above_lowest", "misfit", "lowest_r", *(f"share_{s}" for s in SOURCES)]]
    text += ["## The 20 closest sets", "", markdown(top.assign(push=[f"{p:g}" for p in top.push]))]
    (out / "report.md").write_text("\n".join(text) + "\n")
    closest.to_csv(out / "closest_50.csv", index=False)
    counts.to_csv(out / "counts.csv", index=False)
    shares.to_csv(out / "shares.csv", index=False)
    figures(out, shares, held, published, len(data.ids))
    print("\n".join(text))


def figures(out, shares, held, published, blanks):
    import matplotlib.pyplot as plt

    grey, blue, purple, red, ink = "#8F8C84", "#2C6E9E", "#7A4FA3", "#B23327", "#22252A"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": ink, "text.color": ink})
    names = {"sea": "Sea salt\nmixed", "wood": "Wood\nburning", "char": "Charcoal", "marine": "Polluted\nmarine", "fossil": "Fossil\nfuel", "biomass": "Charcoal\n+ wood"}
    settings = list(dict.fromkeys(shares.setting))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (setting, color) in enumerate(zip(settings, (blue, purple, grey))):
        s = shares[shares.setting == setting].set_index("source").loc[list(names)]
        x = np.arange(len(names)) + 0.22 * (i - (len(settings) - 1) / 2)
        ax.errorbar(x, s["median"], [s["median"] - s["5th"], s["95th"] - s["median"]], fmt="o", color=color, lw=2.5, ms=6,
                    label=f"{setting.replace('_', ', ')} (n = {s.sets.iloc[0]:,} sets)")  # fmt: skip
    for i, name in enumerate(names):
        ax.plot([i - 0.38, i + 0.38], [published[name]] * 2, color=red, lw=2, label="published" if i == 0 else None)
    ax.set_xticks(range(len(names)), names.values())
    ax.set_ylabel("Share of organic matter (%)")
    ax.set_ylim(0)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(out / "1_split_over_all_sets.png", dpi=200, bbox_inches="tight", facecolor="white")
    if len(held.columns):
        fig, axes = plt.subplots(len(held.columns), 1, figsize=(8, 2.4 * len(held.columns)), sharex=True, squeeze=False)
        for ax, column in zip(axes[:, 0], held):
            ax.bar(held.index, held[column], color=blue, width=0.7)
            ax.axhline(12 / blanks, color=red, lw=1.5, label="chance")
            ax.set_ylim(0, 1.05)
            ax.set_title(column.replace("_", ", "), loc="left", fontsize=11)
            ax.set_ylabel("Share of sets")
        axes[0, 0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.25))
        axes[-1, 0].tick_params(axis="x", rotation=60)
        axes[-1, 0].set_xlabel("Field blank (ETAD number)")
        fig.savefig(out / "2_blanks_in_close_sets.png", dpi=200, bbox_inches="tight", facecolor="white")


def check(data):
    """The batch fit and its rotation must end where src/pmf/solver.py, used as in 13, ends."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from src.pmf.solver import fit as one

    chosen, push = data.order[:1], PUSH[1]
    U = np.tile(data.error(chosen), (len(data.X), 1))
    for setting, limit in LIMIT.items():
        ours = solve(data, chosen, setting, push=(push,))
        options = dict(loss="huber" if limit else "quadratic", delta=limit or 4.0)
        z = one(data.X, U, 5, SEEDS[0], max_iter=10000, tol=1e-7, **options)
        q, steps = z["metrics"]["objective"], z["metrics"]["iterations"]
        T = np.eye(5) + push * (1 - np.eye(5))
        for _ in range(60):
            s = z["G"].mean(0)
            G, H = np.maximum(z["G"] / s @ T, 1e-9), np.maximum(np.linalg.solve(T, z["H"] * s[:, None]), 1e-12)
            z = one(data.X, U, 5, SEEDS[0], initial_G=G, initial_H=H, max_iter=4, tol=1e-9, **options)
        gap, rise = abs(ours["objective"][0, 0] / q - 1), 100 * (z["metrics"]["objective"] / q - 1)
        print(f"{setting:12} objective differs by {gap:.0e}; steps {ours['iterations'][0, 0]} and {steps}; "
              f"rise after rotation {ours['rise'][0, 0, 1]:.4f} and {rise:.4f} %", flush=True)  # fmt: skip
        if gap > 1e-6 or abs(ours["rise"][0, 0, 1] - rise) > 1e-3:
            raise SystemExit("The batch fit and the repository's fit disagree: do not use this run")
    print("The batch fit agrees with the repository's fit.")


def confirm(path, out):
    if not (out / "closest_50.csv").exists():
        raise SystemExit("Run `report` first")
    data, top = Data(path, step=1), pd.read_csv(out / "closest_50.csv")
    lines = []
    for setting, group in top.groupby("setting"):
        chosen = group.set.to_numpy()
        z = solve(data, chosen, setting)
        # A seed gives other random numbers on another number of wavenumbers, so the closest of all starts is compared.
        for i, row in enumerate(group.itertuples()):
            seed, turn = np.unravel_index(z["scores"][i, :, :, 0].argmin(), z["scores"].shape[1:3])
            lines.append(dict(blanks=row.blanks, setting=setting, misfit_every_fourth=row.misfit, seed=SEEDS[seed], push=(0.0, *PUSH)[turn])
                         | dict(zip(SCORES, z["scores"][i, seed, turn].astype(float))))  # fmt: skip
    table = pd.DataFrame(lines).sort_values("misfit")
    table.to_csv(out / "closest_50_all_wavenumbers.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("bundle", "check", "run", "report", "confirm"))
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--settings", nargs="+", choices=list(LIMIT), default=list(LIMIT))
    parser.add_argument("--parts", type=int, help=f"stop after this many parts of {PART} sets for each setting")
    a = parser.parse_args()
    if a.stage in ("run", "report", "confirm") and a.out is None:
        parser.error(f"{a.stage} needs OUT_DIR")
    if a.stage == "bundle":
        from importlib import import_module

        from checks_common import ROOT

        if ROOT in a.input.resolve().parents:
            raise SystemExit("INPUT.npz holds laboratory spectra: write it outside the repository")
        m = import_module("13_blanks_loss_rotation")
        np.savez_compressed(a.input, X=m.X, F=m.F, K=m.K, V=m.V, blank=m.BLANK, ids=np.array(m.IDS))
        print(f"{a.input}: {len(m.X)} filters, {len(m.IDS)} blanks, {m.X.shape[1]} wavenumbers")
    elif a.stage == "check":
        check(Data(a.input))
    elif a.stage == "run":
        run(Data(a.input), a.out, a.settings, a.parts)
    elif a.stage == "report":
        report(Data(a.input), a.out)
    else:
        confirm(a.input, a.out)
