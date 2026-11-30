# AGENTS.md — PieceSpice

Guidance for coding agents working in this repository.

**Humans:** [README.md](README.md) · **Results and their records:** [RESULTS.md](RESULTS.md) ·
**How every number is defined:** [docs/measurement_contract.md](docs/measurement_contract.md) ·
**Tiers:** [docs/model-tiers.md](docs/model-tiers.md) · **Engine:**
[docs/custom-solver.md](docs/custom-solver.md) · **Tests:** [docs/testing.md](docs/testing.md)

Do not duplicate a number here that a document already owns. If you need a
figure, read it from its record — this file says *how to work*, not *what the
result was*.

## What this is

Behavioural reduced-order modelling for power semiconductors: a vendor SPICE
`.lib` goes in, a small standard-SPICE subcircuit comes out. The vendor model is
simulated under LTspice to extract seven datasheet curves, those curves are
integrated into charge/fit tables, and the tables are emitted by
`models/netlist_builder.py` (Tier-2) or `models/tpwl_netlist_builder.py`
(Tier-3). `engine/` is a separate custom solver that consumes those tables.

## Setup

```bash
uv sync                    # only `uv add` for new packages — never pip
uv run python -m cli.main doctor     # checks LTspice 26 and the Python env
```

LTspice 26 is a system dependency on Windows. Without it, use the offline test
subset (below); everything that needs a live run is gated on `PIECESPICE_LIVE`.

## Commands

```bash
# Tests
PIECESPICE_LIVE=0 uv run pytest -q          # offline subset — use this while iterating
uv run pytest                                # full live suite (~25 min, needs LTspice)
uv run pytest tests/test_pwlf_fit.py -v      # one module

# Lint gate — CI fails on this
uv run ruff check --select E9,F63,F7,F82 .

# Extraction and fitting
uv run python -c "from pipeline.curves import run_all_curves; run_all_curves('csd16412q5a')"
uv run python -c "from pipeline.fitting import fit_pwl_model; fit_pwl_model('csd16412q5a')"

# Models, records, figures
uv run python -m cli.main parse|sweep|curves|fit|validate|compare ...
uv run python scripts/run_solver_validation.py --basis t4ann     # G7 three-arm record
uv run python scripts/run_rom_figures.py                          # figures/rom/<lib stem>/
uv run python scripts/run_all_figures.py                          # extraction + solver benches
uv run python scripts/run_speedup_benches.py                     # speedup_benches.json
uv run python scripts/verify_benches.py                          # converter bench check
```

`fit`/`validate` take `--tier {2,3}`; Tier-3 adds `--variant {v1,simplis,urom}`.
No console script is installed — always run the module (`python -m cli.main`).

## Testing rules

- **A test that needs LTspice must be gated on `PIECESPICE_LIVE`.** CI runs
  without a key and without LTspice; an ungated live test turns the suite red for
  everyone.
- Fix the failing check, then re-run the subset you touched plus the lint gate.
- Add or update a test for the behaviour you changed, even unasked.
- Never invent a value to make a test pass — see the honesty rule below.

## Layout

| Path | Role |
|---|---|
| `config/inputs/<vendor>.yaml` | Simulation conditions — source of truth per device |
| `config/acceptance.yaml` | Every numeric bar, labelled `recorded_baseline` / `project_decision` |
| `config/converter*.yaml` | Buck / boost / flyback bench operating points |
| `pipeline/` | Curve extraction, fitting, tier runners, solver gate |
| `approximation/` | PWLF fit, RDP, charge integration, TPWL/DEIM, static curves |
| `models/` | Tier-2 and Tier-3 emitters |
| `simulation/` | LTspice subprocess engine and testbenches |
| `engine/` | Custom solver: closed envelope, IR, kernels, ROM, harness |
| `metrics/`, `common/` | Error metrics, plotting helpers |
| `reports/comparison/<vendor>/` | One record per claim; `reports/models/*.lib` are the artifacts |
| `figures/` | `extraction/<vendor>/`, `rom/<lib stem>/`, `solver/<lib stem>/<bench>/` |
| `docs/` | Contracts, guides, vendor defects, encrypted working record |
| `tests/` | `tests/test_engine_*.py` are the solver's set |

## Invariants — do not break these

**Inputs and artifacts**

- `SpiceModels/**` is read-only vendor input. Never edit it.
- Emitted models are ASCII (`.write_text(..., encoding="ascii")`).
- Pin order comes from the `.subckt` header via
  `parser.netlist.resolve_pin_connections` and the YAML `pin_order_semantic`
  map — never by position. EPC2216 is gate-first; CPM2-1200 has a fourth `Tj`
  port driven in volts = °C. A bench that leaves `tj` undriven aborts LTspice.
- LTspice batch mode ignores `.include`/`.lib`;
  `simulation/engine.py::_inline_includes` inlines them. Do not remove it.

**Measurement**

- Never fabricate a metric. Missing evidence is `not_measured` / `[N/A]` **with
  a measured reason** — never imputation, never a substituted arm.
- Never compare two differently-sampled waveforms. Refine both arms or neither;
  an asymmetric refinement produces a worse number and misleads diagnosis. Assert
  convergence with `scripts/check_converged_pair.py` before believing an error.
- A comparison must apply the **same definition to both arms**. LTspice does not
  save subcircuit-internal element currents, so a trace that exists in one arm
  only cannot be the basis of a "solver error" (see `_id_definition` in
  `common/bench_plots.py`).
- DPT device current is `I(Lload)-I(Dclamp)` on both arms; switching energy
  integrates the **signed** value (`abs()` only for timing/peak).
- Acceptance numbers live in `config/acceptance.yaml` only. Change the YAML, not
  the code; a malformed file must fail closed.
- UROM G4 is scored against the independent golden DPT; the Tier-2
  self-comparison survives only as `diagnostic only; never scored`.

**Solver**

- `simulation.engine.SpiceEngine` consumes netlist **text** and never builds or
  parses circuits. `engine/` is a separate package under its own contract: it
  parses only `engine/envelope.py`, never evaluates a SPICE expression, and never
  imports `simulation`.
- The solver **fails closed**: `UnsupportedConstruct` routes to the external
  engine, `NotYetImplemented` stops. Never approximate an element, and never
  ignore a dot-card that changes the solution.
- The engine consumes **tables**. A library that states its channel as
  `G ... VALUE={}` cannot be parsed — build the bench from the ROM (see
  `engine/rom/bench.py::dpt`, `buck`, `boost`).
- Charge/capacitance elements use **delta** slopes in chained soft-abs ramps;
  absolute slopes accumulate and diverged 21× in an audit.

## Conventions

- **Every change gets a newest-first entry in `docs/development-log.md` (IST).**
- Commit messages: `type(scope): subject`, imperative, no plan/tool markers.
- Plots: `loc="center left", bbox_to_anchor=(1.02, 0.5)`, 300 dpi, engineering
  unit formatters. Output goes to `figures/<library stem>/` only — never a
  per-run folder under `reports/`.
- Plot helpers live in `common/plotting.py` and `common/bench_plots.py`;
  notebooks call them with arrays and metadata, they do not plot inline.
- Folders under `figures/` are keyed on the emitted `.lib` stem, so a folder
  cannot disagree with the artifact it holds.
- Retired files go to `MISC/` with the reason recorded; the archive is
  append-only.

## Where the traps live

A defect that is already known is documented, not rediscovered:
[docs/vendor_model_defects.md](docs/vendor_model_defects.md) (VM-01…VM-12,
HOST-01/02) and the "Traps" section of the development log. Read them before
diagnosing a suspicious number; several are traps in the *harness*, not the
model.

The most expensive ones, in one line each:

- A sample average over solver steps over-weights sub-picosecond switch
  closures — converter efficiency must be time-weighted.
- Measuring before the output network settles invents energy (a 100.8 %
  efficiency was recorded once this way).
- Two different quantities printed as one is the `definition_mismatch` the
  measurement contract warns about; the bench code has committed it twice.
- LTspice's internal floor is ~75 ms per invocation; a `n` of 20 cannot resolve
  smaller differences.

## Encryption

Three paths are git-crypt'd and nothing else: `docs/custom-solver.md`,
`docs/development-log.md`, `docs/research/**`. Everything else — this file,
`README.md`, `RESULTS.md`, the measurement contract, the vendor defect catalogue
— is plaintext and renders on GitHub.

CI runs **without** the key and never reads the encrypted three. Without a key
those check out as binary; `git-crypt unlock <keyfile>` restores plaintext. The
key is stored outside the repository — ask the maintainer.
