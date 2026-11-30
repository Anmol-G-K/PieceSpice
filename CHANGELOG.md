# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) — see the
release rules in [CONTRIBUTING.md](CONTRIBUTING.md#versioning-and-releases).

## [Unreleased]

Nothing yet.

## [0.2.0-alpha.1] — 2026-11-30

Early testing. Features are present and measured, but interfaces may move and
parts of the tooling are incomplete.

**Known gaps in this pre-release**

- The TUI covers the pipeline only. The custom engine is reachable through
  scripts (`scripts/run_solver_validation.py`, `run_speedup_benches.py`), not
  through the interactive workbench. See `docs/TODO.md` item 3.
- The engine solves transient only. DC, steady-state and periodic-AC paths are
  planned, not built (`docs/TODO.md` item 1).
- IRFS7730PBF passes the engine gate only under a declared 4 % relaxation.
- JAX batch vectorisation is unmeasured for the single-circuit case
  (`docs/TODO.md` item 2).

### Added

- Custom PWL solver under `engine/`: closed envelope, circuit IR, compiled
  numba kernels, table-driven ROM, and a stage-6 three-arm harness.
- Engine equivalence gate (G7) with both arms resolved at a quarter of the deck
  step; IRFS declared relaxation is printed and recorded, never silent.
- Converter benches: buck, boost and flyback, each measured with golden and
  solver arms on the same deck.
- Speedup measurement across three benches and three arm pairings
  (`reports/comparison/speedup_benches.json`).
- Per-tier ROM comparison figures: `figures/rom/<library stem>/{curves,dpt}/`,
  one folder per emitted `.lib`, all seven tiers, all four vendors.
- `errors.json` beside every bench figure: per-signal error, both wall times,
  point counts, and the `Id` definition actually used.
- Noteboooks 01–07 reworked into a pipeline-to-engine sequence.
- `docs/TODO.md` — open work with the measurements that scope each item.

### Changed

- Figure layout is keyed on the emitted `.lib` stem, so a folder cannot disagree
  with the artifact it holds.
- Thermal `tj` ports are bound and driven in the harness, the solver bench and
  the converter decks; CPM2-1200's Tier-3 library is measurable for the first
  time.
- `AGENTS.md` redrafted as an agent README; results moved out of it into
  `RESULTS.md` and the records that own them.

### Fixed

- Buck the engine solved with the boost switch mapping (`drain=sw, source=0`),
  producing 0.0003 V out — and a 1085× "speedup" against a non-run.
- Speed measurements charged JIT compilation to whichever vendor ran first.
- Converter engine arms solved a lighter, shorter circuit than the deck they
  were compared against.
- `Id` compared across two definitions because LTspice does not save
  subcircuit-internal element currents.

### Security

- Encryption at rest narrowed to the internal working record:
  `docs/custom-solver.md`, `docs/development-log.md`, `docs/research/**`.

## [0.1.0-beta.1] — 2026-11-24

First public pre-release: Tier-2/Tier-3/Tier-4 emitters, UROM canonical and ANN
records, DPT validation, and the buck benchmark.

[Unreleased]: https://github.com/Anmol-G-K/PieceSpice/compare/v0.2.0-alpha.1...HEAD
[0.2.0-alpha.1]: https://github.com/Anmol-G-K/PieceSpice/releases/tag/v0.2.0-alpha.1
[0.1.0-beta.1]: https://github.com/Anmol-G-K/PieceSpice/releases/tag/v0.1.0-beta.1
