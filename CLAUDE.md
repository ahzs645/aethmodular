# CLAUDE.md

The guidance for this repo lives in **[AGENTS.md](AGENTS.md)** — read it before
touching notebooks or `scripts/`. This file exists only so that tools which
look for `CLAUDE.md` by name find it; AGENTS.md is the single source of truth,
so add new guidance there, not here.

AGENTS.md is a router: it holds the repo-wide rules and says which area guide
to read. The two largest areas have their own, each with a `CLAUDE.md` pointer
so they load when you work there:

- [research/ftir_hips_chem/AGENTS.md](research/ftir_hips_chem/AGENTS.md) — notebooks, `scripts/`, plotting, exclusions
- [gallery/AGENTS.md](gallery/AGENTS.md) — the React/D3 gallery and its exporters

Quick orientation:

- [AGENTS.md](AGENTS.md) — the router and repo-wide rules
- [docs/repo-layout.md](docs/repo-layout.md) — top-level zones
- [docs/commands.md](docs/commands.md) — the `aeth` CLI
- [docs/open-items.md](docs/open-items.md) — what still needs a decision
