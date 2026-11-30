<div align="center">

<img src="assets/banner.svg" alt="PieceSpice — High-Fidelity Piecewise SPICE Modeling Framework" width="100%">

**High-Fidelity Piecewise SPICE Modeling Framework**

*Behavioral device ROMs. Standard SPICE output. A separate PWL solver for speed.*

> **You are on the `dev` branch — unreleased work.** This branch is the
> integration branch: what is here is newer than the latest release and is not a
> claim about it. The released state is `main`, currently `0.2.0-alpha.1`
> ([release notes](https://github.com/Anmol-G-K/PieceSpice/releases/tag/v0.2.0-alpha.1)).
>
> **Status: early testing.** The modelling pipeline and the solver are measured
> on four vendors, but interfaces may still move and parts of the tooling are
> incomplete: the TUI covers the pipeline only (the engine is driven by scripts),
> the solver solves transient only, and JAX batch vectorisation is unmeasured.
> Known gaps are listed in [CHANGELOG.md](CHANGELOG.md) and scoped in
> [docs/TODO.md](docs/TODO.md).
> Versions follow [Semantic Versioning](https://semver.org/); the release rules
> are in [CONTRIBUTING.md](CONTRIBUTING.md#versioning-and-releases).

[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LTspice](https://img.shields.io/badge/LTspice-26-orange)](https://www.analog.com/en/resources/design-tools-and-calculators/ltspice-simulator.html)
[![Offline tests](https://img.shields.io/badge/offline%20tests-1028%20passed-brightgreen?logo=pytest&logoColor=white)](docs/testing.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Branch: dev](https://img.shields.io/badge/branch-dev-blue?logo=git&logoColor=white)](https://github.com/Anmol-G-K/PieceSpice/tree/dev)
[![uv](https://img.shields.io/badge/managed%20with-uv-dead00?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)

[![Infineon](https://img.shields.io/badge/supported-Infineon%20%2F%20IR-0A8276?labelColor=1a1a1a)](docs/project-structure.md#validated-devices) [![TI](https://img.shields.io/badge/supported-Texas%20Instruments-CC0000?labelColor=1a1a1a)](docs/project-structure.md#validated-devices) [![EPC](https://img.shields.io/badge/supported-EPC%20GaN-006FBA?labelColor=1a1a1a)](docs/project-structure.md#validated-devices) [![Wolfspeed](https://img.shields.io/badge/supported-Wolfspeed%20SiC-58238C?labelColor=1a1a1a)](docs/project-structure.md#validated-devices)

[![NumPy](https://img.shields.io/badge/NumPy-array%20computing-013243?logo=numpy&logoColor=white&labelColor=1a1a1a)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-sparse%20math-8CAAE6?logo=scipy&logoColor=white&labelColor=1a1a1a)](https://scipy.org/)
[![Numba](https://img.shields.io/badge/Numba-JIT%20kernel-00A3E0?labelColor=1a1a1a)](https://numba.pydata.org/)
[![JAX](https://img.shields.io/badge/JAX-batch%20sweeps-FF6F00?labelColor=1a1a1a)](https://github.com/jax-ml/jax)
[![spicelib](https://img.shields.io/badge/spicelib-LTspice%20I%2FO-yellow?labelColor=1a1a1a)](https://pypi.org/project/spicelib/)
[![pwlf](https://img.shields.io/badge/pwlf-piecewise%20fit-4B8BBE?labelColor=1a1a1a)](https://pypi.org/project/pwlf/)
[![Pydantic](https://img.shields.io/badge/Pydantic-config%20models-E92063?logo=pydantic&logoColor=white&labelColor=1a1a1a)](https://docs.pydantic.dev/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-figures-11557C?logo=matplotlib&logoColor=white&labelColor=1a1a1a)](https://matplotlib.org/)
[![PyYAML](https://img.shields.io/badge/PyYAML-config-3776AB?logo=yaml&logoColor=white&labelColor=1a1a1a)](https://pypi.org/project/PyYAML/)

</div>

> [!NOTE]
> **Main branch.** This is `main`; unreleased work may still be on `dev`.
> A measured number is current only when its JSON record and the code revision
> are named.

---

## What this is

**PieceSpice** turns a vendor MOSFET subcircuit into a compact behavioural model
whose terminal behaviour is measured against the vendor's own model on the same
bench. It sits between full-physics SPICE — accurate, expensive, and
convergence-sensitive — and ideal-switch system tools, which are fast but
resolve neither ringing, switching loss nor edge shape.

The pipeline extracts **seven datasheet curves**, fits channel and charge
tables, and emits an ASCII standard-SPICE subcircuit in four selectable
configurations: **Tier-2 CPWL**, **Tier-3 TPWL** (`v1` / `simplis`), the
registered **Tier-3 `urom`** variant, and **Tier-4 ideal switch + LUT**. A
separate **custom PWL solver** (`engine/`) executes the same fitted tables as
its own engine; its gate, G7, scores it against the same ROM run in LTspice.

The emitted `.lib` is the product — standard SPICE, no custom runtime. The
solver is an optional execution path and never changes what is emitted.

## Install

```bash
git clone <repo-url> PieceSpice
cd PieceSpice
uv sync
uv run python -m cli.main doctor     # checks LTspice, vendor models, artifacts
```

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and LTspice 26
(`LTSPICE_EXE` overrides discovery).

## First model, four commands

```bash
uv run python -m cli.main curves csd16412q5a         # seven datasheet curves
uv run python -m cli.main fit csd16412q5a --tier 2   # emit Tier-2 CPWL
uv run python -m cli.main compare csd16412q5a        # golden vs tiers
uv run python scripts/verify_benches.py              # every bench, one command
```

## Where the numbers are

**All results live in [`docs/RESULTS.md`](docs/RESULTS.md)** — Tier-2 static, the UROM and
ANN gate tables, DPT waveform fidelity, timing/energy, speed, charge, the engine
G7 gate with its speeds, and the buck / boost / flyback benches. The rules under
which any of them may be claimed are in
[`docs/measurement_contract.md`](docs/measurement_contract.md).

## Documentation

| Document | Covers |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | Every measured result, ROM through engine |
| [`docs/getting-started.md`](docs/getting-started.md) | Install, pipeline, CLI reference, where output lands |
| [`docs/model-tiers.md`](docs/model-tiers.md) | The four tiers, artifacts, per-tier fidelity and speed |
| [`docs/custom-solver.md`](docs/custom-solver.md) | Engine architecture, closed envelope, bases, G7 |
| [`docs/testing.md`](docs/testing.md) | Test suite, CI, acceptance policy, rules a change must satisfy |
| [`docs/project-structure.md`](docs/project-structure.md) | Repository layout, validated devices, validity conditions, open work |
| [`docs/measurement_contract.md`](docs/measurement_contract.md) | How a number may be claimed: status labels, sampling, statistics, provenance |
| [`docs/vendor_model_defects.md`](docs/vendor_model_defects.md) | VM-01…VM-12 and HOST-01/02, with the datasheet-vs-golden caveat |
| [`docs/development-log.md`](docs/development-log.md) | Chronological record of every change, newest first |

> The public documentation listed above is plaintext on `main`.
> `docs/custom-solver.md`, `docs/development-log.md` and `docs/research/**`
> remain git-crypt encrypted.

## Status at a glance

| Aspect | Result |
|---|---|
| Tier-2 static fidelity | 3 of 4 accept; IRFS misses its recorded baseline by 0.09 pp |
| UROM canonical C0 | Fidelity 3/4, speed 3/4, timing/energy 0/4 — overall **reject 4/4** |
| UROM keyed ANN | Fidelity **4/4**, timing/energy 0/4 — overall reject 4/4 |
| Custom solver G7 | **4/4 accept** at a 2 % bar, with IRFS under a declared 4 % relaxation |
| Converters | Buck 4/4 complete; boost within 0.02 V of LTspice; flyback golden only |

Speed is bench-scoped. There is no portable speed figure, and the retired
"2×/3×" target is the worked example of what happens when one is claimed.

## Contributing

Every change gets a newest-first entry in
[`docs/development-log.md`](docs/development-log.md). `SpiceModels/**` is
read-only vendor input, emitted models stay ASCII, acceptance bars live in
`config/acceptance.yaml`, and `[N/A]` is reported rather than imputed. The full
rules are in [`docs/testing.md`](docs/testing.md).

## License

MIT — see [`LICENSE`](LICENSE).

<div align="center">
<sub>Built for power-electronics engineers who need both accuracy and speed.</sub>
</div>
