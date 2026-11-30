# TODO — open work

Not a plan of record. Each entry says what is wanted, what already exists so
nobody rebuilds it, the first concrete step, and how we would know it is done.
Anything measured carries its record path; anything speculative says so.

Items 1–3 are our own open threads. Items 4 and 5 come from a survey of how
commercial converter simulators do these things — the capability is described in
engineering terms, no product is named or reproduced.

Status vocabulary matches [measurement-contract](measurement_contract.md):
**measured** (a record exists), **planned** (scoped, not started), **idea**
(not scoped).

| # | Item | Status | Why it is next |
|---|---|---|---|
| 1 | More solver paths: DC, steady state, periodic AC | planned | The engine solves transient only, so half the questions a device model is asked cannot go through it |
| 2 | JAX `vmap` for batch runs (Monte Carlo, DOE) | planned | The inner loop is solved (numba); the *batch* axis is not |
| 3 | TUI that drives the engine | idea | `cli/main.py` is a workbench for the pipeline; the engine has no interactive face |
| 4 | Solver qualities worth adopting | planned | Cheaper, more trustworthy runs — beyond adding more analyses |
| 5 | Plots that answer a question | planned | Our figures show waveforms; they do not let anyone *measure* anything on them |

---

## 1. More solver paths — DC, steady state, periodic AC

**Goal.** The custom engine answers the analyses the pipeline already asks of
LTspice, so a vendor model and its ROM can be compared in one engine instead of
two.

**What exists today**

- The engine parses a closed envelope (`engine/envelope.py`) and solves **`.tran`
  only**. Anything else is `UnsupportedConstruct` and routes to LTspice
  (`engine/fallback.py`) — that routing is deliberate and must stay.
- The LTspice path already sweeps DC: `simulation/engine.py::run_dc_sweep` with
  `DCDirective`, used by seven-curve extraction and by
  `pipeline/fitting.compare_tier2_vs_golden_full`. That is the reference
  behaviour a solver DC path has to reproduce.
- The benches that exist: DPT (`engine/rom/bench.py::dpt`), buck, boost. All
  transient.
- No AC, operating-point or steady-state path exists anywhere in `engine/`.

**1a. DC sweep** — smallest, and it has a reference implementation to diff
against: a `.dc` directive in the IR, a loop over the swept source value, and a
reuse of the existing companion stamps. Validate by running an emitted ROM
through the solver sweep and through the LTspice sweep on the same deck, and
asserting the tolerance the transient kernel already meets (`< 1e-6` on linear
cases, `tests/test_engine_solver.py`).

**1b. Operating point** — a DC solve *is* an operating point once the swept
source stops sweeping; worth exposing as its own analysis because every
small-signal question starts from one.

**1c. Steady state** — stop the transient when the circuit has settled, instead
of running a fixed cycle count. See 4b for how to decide "settled"; the value is
that a 300-cycle buck run stops at the cycle it actually converged on, and the
bench stops paying for cycles that change nothing.

**1d. Periodic AC** — the useful form for a converter is **not** a small-signal
linearisation about a quiescent point; a switching converter has no quiescent
point. It is: perturb a periodic operating point sinusoidally at each frequency,
re-solve to the new periodic steady state, and measure the response amplitude
and phase. That makes the sweep a loop over (frequency → steady-state solve),
so it depends on 1c and is the reason 1c is worth doing first. Bode magnitude
and phase are the deliverable, with the sweep range, spacing (linear/log) and
point count declared per record.

**Done when** each analysis the engine accepts is named in the envelope, the
fallback still routes everything else, and `RESULTS.md` carries the record for
DC and periodic AC against LTspice on the same deck.

**Traps that will bite.** The envelope is a *contract*: adding an analysis means
declaring it, not silently handling it, and a half-built sweep must raise
`NotYetImplemented` rather than return a plausible partial result. A periodic-AC
answer is only as good as the steady-state detector underneath it (4b) — a
sweep that starts each frequency from an unsettled point measures the transient,
not the response.

---

## 2. JAX `vmap` for batch simulation

**Goal.** Many runs of the **same circuit** with different parameters — Monte
Carlo over device spread, Gaussian sensitivity, DOE corner sets — vectorised
over a batch axis.

**What exists today**

- The inner loop is settled: the compiled numba kernel is the executor and the
  reference Python loop is the definition, asserted to `< 1e-6`
  (`tests/test_engine_fast.py`). Numba wins the single-trajectory case
  (`lax.scan` 1.99 µs vs numba 0.82 µs per step), and `fastmath=True` is on 19
  hot kernels.
- **A JAX closure already exists — read it before reopening this.** A four-vendor
  sweep was measured at 313.96 s, of which ROM construction was 313.9 s and the
  solve 0.04 s. That closed *per-vendor batch sweeps*, which is a different
  question from vectorising many conditions of one circuit. Do not cite that
  measurement as evidence against this item.
- Nothing vectorises over trajectories today: `solve_transient` returns one run.

**First step.** A micro-benchmark before any implementation: one circuit, N ∈
{1, 8, 64, 256} parameter draws, `vmap`-over-parameters against a Python loop
calling the numba kernel. Report wall time and per-trajectory cost. The crossover
batch size is the deliverable; if there is no crossover, that is the answer and
the item closes.

**Done when** either a measured crossover exists and `vmap` ships behind it, or
the measurement shows `vmap` never wins for this circuit size and the result is
recorded so nobody re-opens it blind.

**Traps that will bite.** `vmap` wants a pure function of the parameters; the
current solve mutates traces row by row. Compiling a new batch shape is real cost
and must be excluded from the timed path the way the converter bench now warms up
before timing. And a Monte Carlo over a model that has not been validated
per-condition is a distribution over an unvalidated error — the spread it reports
is not evidence about the device.

---

## 3. TUI that drives the engine

**Goal.** One interactive surface for the whole workflow, with the engine as a
first-class citizen rather than a script.

**What exists today**

- `uv run python -m cli.main` opens an interactive workbench; `models` and
  `doctor` are the catalog and environment checks; `parse|sweep|curves|fit|
  validate|compare` are subcommands with `--tier {2,3}` and `--variant`.
- The engine is reachable only through scripts: `run_solver_validation.py`,
  `run_rom_figures.py`, `run_all_figures.py`, `run_speedup_benches.py`.
- Every engine surface writes a record (`solver_validation_t4ann.json`,
  `speedup_benches.json`) and figures into `figures/solver/<lib stem>/<bench>/`.

**First step.** One journey end to end — choose a vendor, pick a tier, run the
solver on the DPT, show the error and the wall time, reveal the record path.
Adding a menu per script is the failure mode: the TUI should call the same
functions the scripts call, so there is one code path and not two.

**Done when** a user can go from "which vendors exist" to "here is the G7 verdict
and where its record lives" without reading a JSON by hand.

**Traps that will bite.** Do not reimplement measurement logic in the TUI; call
`pipeline.solver_gate` and `engine.harness.comparison`. And it must show
`not_measured` with its reason rather than hiding an arm that failed — the
project's credibility rests on that distinction staying visible.

---

## 4. Solver qualities worth adopting

Each of these is a property of the *run*, not a new analysis. They are cheap in
code and expensive to be without.

**4a. Step selection that predicts, not just reacts.** Today the controller
compares a local error estimate against a tolerance and grows or shrinks the
step. A predictive selector uses the *observed* rate of change of the state to
choose the next step directly, then falls back to error control near events. The
distinction matters on switching circuits: the derivative is flat, then violent,
and a controller that only reacts spends its first steps after each edge
recovering. Prototype it as a policy behind the existing controller and A/B it
on the DPT — same benches, same resolution, report the step count and wall time
at equal error.

**4b. A convergence criterion for "settled" that is stated in state variables.**
Proposed definition: stop when, over one switching period, the RMS of every
state variable and of its dominant non-DC harmonic stops changing by more than a
declared tolerance. This is checkable, it is the same criterion for every
circuit, and it replaces "run 300 cycles and hope". It also gives the converter
benches a defensible answer to "how long is long enough" that today is a
hand-chosen cycle count.

**4c. Declare the step floor and the solver type in the record.** Fixed versus
adaptive, the minimum step, and the criterion that ended the run belong in the
JSON beside the numbers. A speed claim whose step policy is unstated is not
reproducible.

**4d. Loss and temperature as a first-class input, not a post-process.** The
emitted Tier-4 switch carries loss LUT metadata that nothing consumes, and
thermal injection is opt-in with `not_configured` meaning N/A. Making
conduction/switching loss a function of gate state and junction temperature is a
modelling task, and it is the one that turns "efficiency 99.87 %" from a
self-consistency check into a prediction.

**Done when** 4a and 4b are measured on the converter benches with before/after
step counts, 4c is in every engine record, and 4d has a record or an explicit
`not_measured`.

---

## 5. Plots that answer a question

Our figures show waveforms well and let nobody measure them. Everything below is
about the *reading* of a figure, not its looks.

**What exists today**

- `common/plotting.py` and `common/bench_plots.py` produce 300 dpi overlays and
  per-signal error tables, with engineering-unit formatters and a fixed legend
  placement.
- Records are JSON (`errors.json`, `curves.json`, `speedup_benches.json`), so the
  numbers are reproducible — but a reader looking at a PNG cannot get a value
  out of it, compare it with a measurement, or see the harmonic content.

**5a. Cursors with readouts.** Two cursors per axis, showing x and y at each and
the min / max / peak-to-peak between them, with a jump to the global extremum.
For our switching figures this is the difference between "the drain voltage
overshoots" and "the overshoot is 20.83 V against 20.83 V". Implement in the
notebook helper (`common/bench_plots.py`), driven by the recorded arrays, so the
legend and the numbers cannot disagree.

**5b. Dual axis for the pairs we always plot together.** `Vds` against `Id`, gate
drive against drain current. Different units, same time base, one figure — with
the axis colours tied to their traces so the mapping is unambiguous.

**5c. Harmonic analysis of a switching waveform.** A DFT over a declared window
with a declared fundamental, reporting per-harmonic magnitude and THD/WTHD. The
window choice is the whole problem: a converter's spectrum is only meaningful
over an integer number of switching periods, so the window must be stated in the
record, not defaulted. This is the plot that would let us say something about
ringing and EMI instead of describing it.

**5d. Export and re-import of trace data.** Every figure should be able to write
its underlying traces as CSV, and read an external CSV back in as an extra
reference arm — so a bench measurement, a scope capture, or another simulator's
output can be laid on the same axes as our golden and ROM arms without any
conversion script.

**5e. Chart → plot → signal structure.** Several stacked panels sharing one time
axis, each panel able to hold more than one signal, with per-panel axis limits
and a legend that states which arm is which. Our current 3-panel DPT overlay is
the degenerate case of this; the missing part is arbitrary composition without
writing new plotting code per bench.

**5f. Zoom state worth keeping.** Previous/next zoom history in the notebook
helper, so a reader can move between "the whole run" and "this edge" without
re-running the notebook.

**Done when** a figure and its `errors.json` can be read together to answer a
question neither answers alone, and 5c has a record with a stated window.

**Traps that will bite.** A cursor placed by hand is a new measurement with no
provenance; if it feeds a claim it belongs in the record, not in a screenshot.
DFT of a truncated window invents harmonics at the edges — the window must be an
integer number of periods and must be written down. And no plotting feature may
change a number: the figure reads the record, it never recomputes it.

---

## Smaller items, not yet scoped

- **Fidelity levers, documented but not implemented:** error-driven node
  placement (Elber / Burenkov curvature-based) and spline/Chebyshev sampling
  (A-LA-CARTE / STEAM). No measurement says they beat the current fit.
- **IRFS G7 residual** (2.71 / 3.55 %) remains unattributed under its declared
  4 % relaxation. Two attributions were tried and both made it worse; the record
  says so.
- **Flyback's ~20 % gap** between the loss-free prediction (5.00 V) and the
  measured 3.72–4.04 V is not yet attributed. Next step is a conduction-mode
  check, not an adjustment.
- **`docs/development-log.md` entry** for the encryption revert and the
  AGENTS.md redraft is still owed by the rules that file states.
