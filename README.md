<div align="center">

<img src="assets/banner.svg" alt="PieceSpice — High-Fidelity Piecewise SPICE Modeling Framework" width="100%">

**High-Fidelity Piecewise SPICE Modeling Framework**

*Behavioral device ROMs. Standard SPICE output. A separate PWL solver for speed.*

[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LTspice](https://img.shields.io/badge/LTspice-26-orange)](https://www.analog.com/en/resources/design-tools-and-calculators/ltspice-simulator.html)
[![Offline tests](https://img.shields.io/badge/offline%20tests-1008%20passed-brightgreen?logo=pytest&logoColor=white)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![uv](https://img.shields.io/badge/managed%20with-uv-dead00?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)

[![Infineon](https://img.shields.io/badge/supported-Infineon%20%2F%20IR-0A8276?labelColor=1a1a1a)](#validated-devices) [![TI](https://img.shields.io/badge/supported-Texas%20Instruments-CC0000?labelColor=1a1a1a)](#validated-devices) [![EPC](https://img.shields.io/badge/supported-EPC%20GaN-006FBA?labelColor=1a1a1a)](#validated-devices) [![Wolfspeed](https://img.shields.io/badge/supported-Wolfspeed%20SiC-58238C?labelColor=1a1a1a)](#validated-devices)

[![NumPy](https://img.shields.io/badge/NumPy-array%20computing-013243?logo=numpy&logoColor=white&labelColor=1a1a1a)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-sparse%20math-8CAAE6?logo=scipy&logoColor=white&labelColor=1a1a1a)](https://scipy.org/)
[![Numba](https://img.shields.io/badge/Numba-JIT%20kernel-00A3E0?labelColor=1a1a1a)](https://numba.pydata.org/)
[![JAX](https://img.shields.io/badge/JAX-batch%20sweeps-FF6F00?labelColor=1a1a1a)](https://github.com/jax-ml/jax)
[![spicelib](https://img.shields.io/badge/spicelib-LTspice%20I%2FO-yellow?labelColor=1a1a1a)](https://pypi.org/project/spicelib/)
[![pwlf](https://img.shields.io/badge/pwlf-piecewise%20fit-4B8BBE?labelColor=1a1a1a)](https://pypi.org/project/pwlf/)
[![Pydantic](https://img.shields.io/badge/Pydantic-config%20models-E92063?logo=pydantic&logoColor=white&labelColor=1a1a1a)](https://docs.pydantic.dev/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-figures-11557C?logo=matplotlib&logoColor=white&labelColor=1a1a1a)](https://matplotlib.org/)
[![PyYAML](https://img.shields.io/badge/PyYAML-config-3776AB?logo=yaml&logoColor=white&labelColor=1a1a1a)](https://pypi.org/project/PyYAML/)

*Vendor `.lib` in → validated Tier-2 CPWL, Tier-3 TPWL / UROM, or Tier-4 ideal switch + LUT out.*

</div>

> [!WARNING]
> **Development branch.** This is `dev`; APIs, records and generated artifacts
> may move. A measured number is current only when its JSON record and the
> code revision are named.

---

## Status labels

Key measured, declared and status claims in this file use one of these labels:

| Label | Meaning |
|---|---|
| `[MEASURED]` | Recomputed from a recorded JSON artifact at the stated conditions. |
| `[DECLARED]` | A policy bar, relaxation or project decision; not a measurement. |
| `[LOCKED]` | The model form is closed; do not reopen it without new evidence. |
| `[ACCEPT]` / `[REJECT]` | Gate verdict from `config/acceptance.yaml` and the named record. |
| `[N/A]` | The bench did not complete, or the required input/power is missing. No imputation. |
| `[HISTORICAL]` | Superseded result retained for provenance; not current evidence. |

**Scope labels for results.** `model` means ROM versus vendor golden; `engine`
means the custom solver versus the same ROM in LTspice; `total` means solver
versus vendor golden. Do not compare across these scopes.

---

## Overview

**PieceSpice** turns a vendor MOSFET subcircuit into a compact behavioral model
whose terminal behavior is measured against the vendor's own model under the
same bench. It targets the gap between full-physics SPICE, which is accurate
but expensive and convergence-sensitive, and ideal-switch system tools, which
are fast but do not resolve ringing, switching loss or edge shape.

The pipeline extracts **seven datasheet curves** from a vendor `.lib`, fits
charge and channel tables, and emits an ASCII standard-SPICE subcircuit. Four
model configurations are selectable:

- **Tier-2 CPWL** — the original compact piecewise-linear channel with a
  `tanh` saturation knee and charge-conserving capacitors.
- **Tier-3 TPWL** — a trajectory piecewise-linear terminal model fitted to a
  captured double-pulse trajectory. `v1` is the default; `simplis` is the
  voltage-axis PWL-charge variant.
- **Tier-3 `urom`** — a registered Tier-3 variant, not a fifth tier. The
  canonical C0 basis is the Tier-2 channel/charge emitter; the keyed ANN basis
  is a separate non-default candidate.
- **Tier-4 ideal switch + LUT** — a system-level fast tier whose loss LUT is
  comment metadata. Its waveform-fidelity gate is retired by design.

The **custom PWL solver** under `engine/` is a separate execution layer, not a
fifth model tier. It consumes the same fitted tables as ROMs, performs one
linear solve per piecewise-linear region, and localises switch events exactly.
Its gate, G7, scores the engine against the **same ROM executed by LTspice**.

<a id="tier-2--cpwl"></a>
<a id="tier-3--tpwl-v1"></a>
<a id="tier-3--simplis"></a>

### Tier labels and artifacts

| Tier | Artifact | Role | Status |
|---|---|---|---|
| **Tier-2 CPWL** | `<vendor>_PIECESPICE_T2.lib` | Cheapest static/charge ROM; standard SPICE | `[LOCKED]` |
| **Tier-3 `v1` TPWL** | `<vendor>_PIECESPICE_T3.lib` | Trajectory terminal model | `[LOCKED]`; slower than golden at matched 2-pulse |
| **Tier-3 `simplis`** | `<vendor>_PIECESPICE_T3_simplis.lib` | PWL charge tables on the voltage axis | `[LOCKED]`; mixed waveform fidelity |
| **Tier-3 `urom` C0** | `<vendor>_PIECSPICE_UROM.lib` | Canonical unified ROM; G0-G6 record | `[REJECT]` 4/4 (G4) |
| **Tier-3 `urom` ANN** | `<vendor>_PIECSPICE_UROM_ann_trap-default.lib` | Keyed non-default ANN basis | `[REJECT]` 4/4 overall; fidelity 4/4 |
| **Tier-4 ideal switch** | `<vendor>_PIECESPICE_T4.lib` | System-level fast tier; LUT metadata | `[MEASURED]`; waveform gate retired |
| **Tier-4 ANN** | `<vendor>_PIECESPICE_T4_ann.lib` | ANN channel/charge candidate | `[MEASURED]`; separate record, no all-pass G4 |
| **Custom solver** | `engine/` + `solver_validation_t4ann.json` | PWL MNA solver, default basis `t4ann` | G7 4/4; IRFS 4% declared relaxation |

---

## Architecture

```text
vendor .lib (read-only)
        │
        ▼
LTspice extraction ───────────────► config/outputs/<vendor>/curve*.yaml
        │                                      │
        │                                      ▼
        │                         fit / charge / PWL tables
        │                                      │
        ├───────────────► Tier-2/Tier-3/Tier-4 emitters
        │                         │
        │                         ▼
        │              reports/models/*.lib  ──► any SPICE flow
        │
        └───────────────► solver ROM (tables + hash)
                                  │
                                  ▼
                         engine/ PWL MNA solver
                                  │
                                  ▼
                    G7: solver vs the same ROM in LTspice
```

The emitted `.lib` remains the product artifact: standard SPICE, no custom
runtime. The solver is an optional execution path for the same fitted model,
and it does not change the emitted library.

### Extraction and fitting

- `pipeline/curves.py` runs the seven-curve extraction.
- `pipeline/fitting.py` builds the Tier-2 `PWLModelSpec` and emits Tier-2.
- `pipeline/tier3.py`, `pipeline/tier3_simplis.py`, `pipeline/tier4.py` and
  `pipeline/unified_rom.py` build the remaining records and artifacts.
- `models/*_netlist_builder.py` emit ASCII SPICE subcircuits.
- `config/inputs/<vendor>.yaml` is the operating-point source of truth.
- Pin order is resolved from the `.subckt` header using
  `pin_order_semantic`; never by position. EPC2216 is gate-first, and
  CPM2-1200's fourth `Tj` port must stay driven.

### Custom solver envelope

`engine/envelope.py` is intentionally closed:

| Construct | Status |
|---|---|
| `R`, `C`, `L`, `V`, `I`, `D`, `S`, `X` | Supported in the fast path |
| `PWL_CAP`, `PWL_CHANNEL` | ROM table constructs |
| `.op`, `.tran` | Supported |
| `.dc` | Planned; not implemented |
| `.ac`, `.noise` | External fallback only |
| `.param`, `.ic`, `.nodeset`, `uic`, behavioural expressions | Refused; fallback or stop |

`engine/fallback.py` decides **before the first step**. Anything outside the
envelope is routed to an external SPICE engine or raises
`FallbackUnavailable`; it is never silently approximated. A fallback result
carries a warning, and fallback time is never credited as solver time.

---

## Current measured status

All values below are `[MEASURED]` unless labelled otherwise. Full records live
under `reports/comparison/<vendor>/`.

### Model fidelity `[MEASURED]`

**Static Curve-1 relative RMSE** (`mean(per_curve_peak_rel_rmse_pct)`):

| Device | Tier-2 | Tier-3 `v1` emitted | Tier-3 `simplis` |
|---|---:|---:|---:|
| IRFS7730PBF | 7.07 % | 1.70 % | 7.0683 % |
| CSD16412Q5A | 8.49 % | 2.15 % | 8.4935 % |
| EPC2216 | 2.04 % | 7.22 % | 2.0394 % |
| CPM2-1200 | 3.43 % | 0.97 % | 3.4287 % |

Tier-2 worst endpoint is ≤ 4.13 % at the configured `Vds_sweep_max`. Tier-2,
Tier-3 `v1` and Tier-3 `simplis` are `[LOCKED]`.

**DPT terminal-waveform error** (`Vds / Id`, device current
`I(Lload)-I(Dclamp)` on both arms):

| Device | Tier-3 `v1` | Tier-3 `simplis` |
|---|---:|---:|
| IRFS7730PBF | 12.70 / 10.96 % | 8.704 / 8.517 % |
| CSD16412Q5A | 2.92 / 4.90 % | 5.116 / 4.212 % |
| EPC2216 | 2.85 / 1.47 % | 2.949 / 1.764 % |
| CPM2-1200 | 4.38 / 5.19 % | 3.853 / 4.558 % |

These are full-waveform numbers; they do not imply accurate switching edges.
`tr`/`tf` deviate on several devices, and 70-100 % of the waveform error sits
inside the ±50 ns edge windows. The edge-timing limit is a recorded limitation,
not a hidden pass.

### Matched-condition speed `[MEASURED]`

At matched 2-pulse, forced 2 ns-step conditions, neither waveform-resolving
configuration shows a significant speedup against the vendor golden:

| Device | Tier-2 solver | Tier-3 `v1` solver |
|---|---:|---:|
| IRFS7730PBF | 0.875× | 0.5827× |
| CSD16412Q5A | 1.173× | 0.0946× |
| EPC2216 | 1.011× | 0.4202× |
| CPM2-1200 | 0.945× | 0.1788× |

The 20-pulse adaptive `simplis` bench is a separate, scoped measurement:
solver/wall speedups are **1.0705× / 1.0449×**, **5.1455× / 2.9237×**,
**1.1473× / 1.0686×** and **1.1004× / 1.0059×** for IRFS / TI / EPC / CPM2.
Only TI exceeds 5×; its golden is globally stiff. No global or portable speed
claim is made.

<a id="tier-3-urom"></a>

### Tier-3 UROM — `[REJECT]` 4/4 `[MEASURED]`

The canonical C0 record (`channel_basis=tier2`) is emitted as
`<vendor>_PIECSPICE_UROM.lib`. The overall verdict is **`reject` on all four
vendors** because the independent golden G4 timing/energy gate rejects every
row, even where fidelity or speed pass:

| Device | Fidelity | G4 timing/energy | G5 speed | Overall |
|---|---|---|---|---|
| IRFS7730PBF | `[REJECT]` (G1 7.1596 %; G3 10.0001 / 9.0085 %) | `[REJECT]` | `[REJECT]` | **`[REJECT]`** |
| CSD16412Q5A | `[ACCEPT]` | `[REJECT]` | `[ACCEPT]` | **`[REJECT]`** |
| EPC2216 | `[ACCEPT]` | `[REJECT]` | `[ACCEPT]` | **`[REJECT]`** |
| CPM2-1200 | `[ACCEPT]` | `[REJECT]` | `[ACCEPT]` | **`[REJECT]`** |

The keyed ANN basis (`--basis ann`) is non-default: its fidelity gates pass
4/4, G4 rejects 4/4, and G5 accepts TI / EPC / CPM2 while rejecting IRFS.
`G4_tier2_regression` is retained only as a diagnostic; it is never scored.
`config/acceptance.yaml` is the sole source of acceptance numbers and labels
(`recorded_baseline` vs `project_decision`).

<a id="tier-4--ideal-switch"></a>

### Tier-4 — ideal switch and LUT `[MEASURED]`

Tier-4 is a **system-level** tier, not a waveform model. It emits a standard
SPICE ideal switch with a measured conduction/switching loss LUT kept as
comments for offline post-processing. The DPT waveform gate is retired by
design: no dv/dt, Miller droop, ringing or reverse-recovery fidelity is
claimed. The recorded DPT efficiency remains `[N/A]` because it lacks explicit
converter output power; the buck bench supplies a separate completion check.

Tier-4 ANN is a separate candidate (`run_vendor_ann`,
`<vendor>_PIECESPICE_T4_ann.lib`). Its G4 pass counts are not all-pass; do not
read its fidelity-only rows as an overall acceptance.

### Buck completion `[MEASURED]`

The custom solver runs the Tier-4 buck model for every vendor. These are
converter completion and output measurements, not golden-vs-Tier-4 waveform
fidelity:

| Vendor | Vout | I_L | Efficiency | Steps |
|---|---:|---:|---:|---:|
| EPC2216 | 5.3297 V | 1.0591 A | 99.71 % | 401,925 |
| CSD16412Q5A | 5.3506 V | 1.0786 A | 98.23 % | 200,957 |
| CPM2-1200 | 5.3746 V | 1.0828 A | 97.34 % | 181,629 |
| IRFS7730PBF | 5.3553 V | 1.0834 A | 97.54 % | 226,570 |

The IRFS row is the result of carrying the diode junction capacitance; before
that fix it did not reach the end of the 1.5 ms schedule and was recorded
`[N/A]`. The buck bench uses time-weighted averages; a sample average
over-weights sub-picosecond switch-closure samples and is not used.

**Boost and flyback `[MEASURED]`.** The boost bench agrees with the golden arm
within 0.05 V and 0.05 percentage points on all four vendors. The flyback is
routed to external SPICE because the solver envelope has no coupled inductor
(`element:K`); the golden arm is recorded at 3.72-4.04 V / 79.6-80.7 %, while
the loss-free law predicts 5.00 V. The discrepancy is open and recorded, not
explained away.

---

## Custom PWL solver

`engine/` is a **separate engine under its own contract**, not a replacement
for LTspice and not a general SPICE clone.

- `engine/ir/` builds the circuit IR, restricted deck reader and structural MNA.
- `engine/solver/companions.py` assembles companion models; a step has one
  linear solve per region and no Newton iteration.
- `engine/solver/device.py` implements PWL diode, switch and charge-capacitor
  devices; a switch is the only discontinuous device that truncates a step.
- `engine/solver/channel.py` carries the ROM channel as a triangulated
  `Id(Vgs,Vds)` plane table.
- `engine/solver/transient.py` is the readable reference executor; event
  instants are bisected rather than snapped to the step grid.
- `engine/solver/fastloop.py` is the compiled numba executor: the whole
  transient loop runs inside one call, with divided-difference local-error
  control and exact switch-event localisation.
- `engine/rom/` turns a fitted basis into a versioned, SHA-256-checked table
  artifact. Bases are `tier2`, `ann` and `t4ann`; the current G7 default is
  `t4ann`.
- `engine/harness/comparison.py` measures three arms on one bench: golden in
  LTspice, emitted ROM in LTspice, solver on the same ROM.
- `pipeline/solver_gate.py` is G7; `pipeline/solver_policy.py` reads the
  `solver:` section of `config/acceptance.yaml`.
- `scripts/verify_benches.py` runs the buck, boost, flyback and DPT checks
  together.

### G7 — engine error against the same ROM `[MEASURED]`

Both arms are resolved: the equivalence comparison runs at the deck's maximum
step divided by **4** (0.5 ns for the 2 ns deck). The bar is `[DECLARED]` at
2.0 %; the per-vendor IRFS relaxation is `[DECLARED]` at 4.0 % and is printed
with the verdict.

| Vendor | Engine Vds / Id | Speed | Verdict |
|---|---:|---:|---|
| EPC2216 | 0.15 / 0.24 % | 9.87× | `[ACCEPT]` |
| CSD16412Q5A | 0.61 / 1.42 % | 11.20× | `[ACCEPT]` |
| CPM2-1200 | 0.70 / 1.30 % | 11.24× | `[ACCEPT]` |
| IRFS7730PBF | 2.71 / 3.55 % | 7.92× | `[ACCEPT]` with 4% relaxation |

The IRFS residual does not converge under a 20× refinement of both arms
(2.54 → 2.57 → 2.76 %), so it is a model-level reconstruction error, not an
engine term. The default is `t4ann`; G7 is **not** total model-vs-golden error.

**All three bases compile and integrate `[MEASURED]`.** A tabulated body diode
with no `.model` used to fall through the diode branch and hit `KeyError: ''` in
`engine/solver/companions.py`, so only `t4ann` ran. Fixed; EPC2216 DPT now
builds and steps on every basis:

| Basis | Elements | Steps (adaptive, deck ceiling) |
|---|---:|---:|
| `tier2` | 10 | 7,995 |
| `ann` | 10 | 8,785 |
| `t4ann` | 11 | 7,957 |

`PIECESPICE_LIVE=1 pytest tests/test_engine_rom.py tests/test_engine_solver.py
tests/test_engine_fast.py tests/test_engine_pwl.py` → **64 passed**.

---

## Quick start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- LTspice 26 (system install; `LTSPICE_EXE` overrides discovery)

```bash
git clone <repo-url> PieceSpice
cd PieceSpice
uv sync
```

### Extract curves and emit Tier-2

```bash
uv run python -c "from pipeline.curves import run_all_curves; run_all_curves('csd16412q5a')"
uv run python -c "from pipeline.fitting import fit_pwl_model; fit_pwl_model('csd16412q5a')"
```

### CLI

```bash
uv run python -m cli.main                    # interactive workbench
uv run python -m cli.main models             # catalog / SpiceModels status
uv run python -m cli.main doctor             # environment check
uv run python -m cli.main curves csd16412q5a # seven curves
uv run python -m cli.main parse SpiceModels/EPC2216_V0_PSPICE.net
```

Tier and variant selection is explicit:

```bash
uv run python -m cli.main fit csd16412q5a --tier 2
uv run python -m cli.main fit csd16412q5a --tier 3
uv run python -m cli.main fit csd16412q5a --tier 3 --variant simplis
uv run python -m cli.main fit csd16412q5a --tier 3 --variant urom
uv run python -m cli.main fit csd16412q5a --tier 4
uv run python -m cli.main compare csd16412q5a
```

The `solver` command prints G7; `--measure` runs the comparison first:

```bash
uv run python -m cli.main solver epc2216
uv run python -m cli.main solver epc2216 --measure
```

Run the combined bench check:

```bash
uv run python scripts/verify_benches.py
```

Outputs:

```text
config/outputs/<vendor>/        extracted curve data (YAML)
reports/models/                 final .T2 / .T3 / .T3_simplis / .T4 / UROM .lib files
reports/comparison/<vendor>/    fidelity, DPT, UROM, Tier-4 and solver records
figures/<vendor>/               extraction and DPT figures
figures/converter/              buck / boost / flyback converter figures
```

---

## Validated devices

| Vendor | Device | Technology | Status |
|---|---|---|---|
| Infineon / IR | IRFS7730PBF | Si MODPEX LEVEL=1 | 7/7 curves `[MEASURED]` |
| Texas Instruments | CSD16412Q5A | Si PSpice LEVEL=7 | 7/7 curves `[MEASURED]` |
| EPC | EPC2216 | GaN eGaN (behavioral) | 7/7 curves `[MEASURED]` |
| Wolfspeed | CPM2-1200-0025B | SiC bare die (`Tj` port) | 7/7 curves `[MEASURED]` |

> **Vendor-model caveat.** Matching the vendor golden is not the same as
> matching the datasheet. Extracted currents exceed the datasheet ratings for
> some vendor models (VM-04/VM-06). Fidelity claims in this README are against
> the vendor subcircuit, not physical device ratings.

---

## Conditions of validity

- The reference is the vendor golden subcircuit at LTspice defaults unless a
  row says otherwise.
- Matched-condition DPT runs use two pulses, a **2 ns maximum step**, a 14 µs
  end time, 25 °C, and the same bench/tolerances/method on both arms.
- Device current is **`I(Lload)-I(Dclamp)`** on both golden and ROM arms.
  Switching energy integrates the **signed** device current; `abs()` is only
  for G3/timing/peak comparisons.
- An aborted or truncated run is a failure, never a speedup. `[N/A]` means the
  bench did not complete; no value is imputed.
- The 20-pulse adaptive bench is a separate scoped measurement (176 µs,
  3 repeats, medians, EPC golden at its documented 100 ns cap, CPM2 `Tj`
  driven).
- Static “worst endpoint” is measured at the configured `Vds_sweep_max`, not
  at an interior best case.
- `docs/**` links are work in progress and git-crypt encrypted.

---

## Testing

Current LTspice-free suite at HEAD:

```text
1008 passed, 35 skipped, 1 deselected, 1 warning in 441.39s
```

```bash
PIECESPICE_LIVE=0 uv run pytest -q \
  --deselect tests/test_netlist_builder.py::test_tier2_simulates_and_matches
```

`pytest --collect-only` reports **1044 tests**. The latest full-live baseline,
**1044 passed** at `076a61d`, is `[HISTORICAL]`: it predates the latest solver
and diode-capacitance changes. The last GitHub CI run recorded here was green
at `17d927b`; re-check the current revision before quoting it.

The offline suite skips the live engine modules. Run the targeted live command
above to exercise the solver ROM bases after engine changes.

Useful targeted commands:

```bash
uv run pytest tests/test_engine_*.py -q
uv run pytest tests/test_engine_ltspice.py -q
uv run pytest tests/test_pwlf_fit.py -v
uv run python scripts/verify_benches.py
```

---

## Project structure

```text
PieceSpice/
├── approximation/        # PWLF, RDP, charge integration, smoothing,
│                         # static curves, TPWL/DEIM
├── cli/                  # interactive workbench and non-interactive commands
├── common/               # shared types, plotting, diagnostics, acceptance
├── config/
│   ├── inputs/           # per-vendor conditions (source of truth)
│   ├── acceptance.yaml   # declared gates and provenance labels
│   ├── converter.yaml    # buck operating point and model selection
│   ├── converter_boost.yaml
│   ├── converter_flyback.yaml
│   └── outputs/          # extracted curves
├── data/                 # captured golden switching waveforms
├── docs/                 # WIP; git-crypt encrypted
├── engine/
│   ├── envelope.py       # closed solver envelope
│   ├── fallback.py       # fail-closed routing to external SPICE
│   ├── ir/               # circuit IR, restricted reader, MNA
│   ├── solver/           # companion models, PWL devices, transient kernels
│   ├── rom/              # solver ROM spec, artifact, DPT bench
│   └── harness/          # three-arm solver validation
├── figures/              # extraction, DPT and converter plots
├── metrics/              # static, switching, loss and comparison metrics
├── models/               # Tier-2/Tier-3/Tier-4 emitters
├── notebooks/            # 01 extraction · 02 approximation · 03 DPT
│                         # 04 buck · 05 validation
├── parser/               # pin/subcircuit parsing
├── pipeline/             # curves, fitting, tier3, tier4, UROM,
│                         # solver policy and G7 gate
├── reporting/            # HTML report generator
├── reports/
│   ├── models/           # emitted .lib artifacts (tracked finals only)
│   └── comparison/       # per-vendor JSON records
├── scripts/              # solver validation, bench checks, profiling
├── simulation/
│   ├── engine.py         # LTspice subprocess and RawRead
│   └── testbenches/      # DPT, buck, boost, flyback benches
├── SpiceModels/          # vendor inputs; read-only
└── tests/                # pytest suite
```

The former `tier3/` package is folded into the paths above. Final generated
libs are tracked; experimental charge/hybrid candidates and
`SpiceModels/**` are ignored.

---

## Notebooks

| Notebook | Purpose |
|---|---|
| [`01_datasheet_curves_extraction`](notebooks/01_datasheet_curves_extraction.ipynb) | Extract the seven curves from a configured vendor |
| [`02_piecewise_approximation`](notebooks/02_piecewise_approximation.ipynb) | Fit → compress → charge-integrate → smooth → synthesize |
| [`03_double_pulse_transients`](notebooks/03_double_pulse_transients.ipynb) | Golden vs Tier-2 vs Tier-3 DPT waveforms and timing |
| [`04a_simple_switching_subset`](notebooks/04a_simple_switching_subset.ipynb) | Golden-vs-Tier-2 resistive-load switching subset |
| [`04_buck_converter_benchmark`](notebooks/04_buck_converter_benchmark.ipynb) | Buck benchmark with measured Vout / I_L / I_C and N/A guards |
| [`05_comprehensive_validation_report`](notebooks/05_comprehensive_validation_report.ipynb) | Tier-2 and Tier-3 validation, measured numbers only |

---

## Known limitations and open work

- **Live engine validation.** Re-run the live engine modules and a full live
  suite at the current revision; the offline suite does not execute them.
- **Full-live status.** The last full-live 1044-pass run is historical. Re-run
  it after the solver fixes and record the result.
- **IRFS G7 relaxation.** The 4% relaxation is declared and measured, not a
  silent pass. Attribute the model-level residual or keep the relaxed verdict.
- **Table-node placement.** Current grid sweeps are uniform; error-driven node
  placement (local curvature) is the next fidelity lever.
- **Charge data.** Multi-bias Cgd, Qoss and gate-charge data are only partly
  available; missing axes are `[N/A]`, never synthesized.
- **Converter/thermal scope.** Tier-4 efficiency requires explicit converter
  output power; thermal injection requires a configured thermal block.
- **Portability.** Speed is bench-scoped. Add devices and workloads before
  making any portable speed claim.

Backend: **LTspice 26 + spicelib**, out of process. No PySpice or ngspice
dependency remains. Vendor defects are catalogued in
[`docs/vendor_model_defects.md`](docs/vendor_model_defects.md) (VM-01…VM-12,
HOST-01/02).

---

## Contributing

- Every code or documentation change gets a newest-first entry in
  [`docs/development-log.md`](docs/development-log.md) with an IST timestamp.
- `SpiceModels/**` is read-only vendor input.
- Emitted models stay ASCII.
- Acceptance bars live in `config/acceptance.yaml`; edit the YAML, not code.
- Plots use `loc="center left", bbox_to_anchor=(1.02, 0.5)`, 300 dpi,
  engineering unit formatters; outputs go under `figures/<model>/` only.
- Never fabricate a metric: report `[N/A]` when a bench did not complete, and
  name the record and scope for every number.

---

## License

PieceSpice is licensed under the MIT License. The full text is in
[`LICENSE`](LICENSE).

<div align="center">
<sub>Built for power-electronics engineers who need both accuracy and speed.</sub>
</div>
