"""Bench overlays: the golden arm and the engine arm on one deck.

Every converter notebook asks the same three questions, so they are answered
here once:

1. what does the reference compute, and what does the engine compute, for the
   same netlist and the same operating point;
2. how far apart are **Vo, Id, Io, Iin, IL, Vc, Ic** — all of them, not a
   chosen subset;
3. what does that cost or save in time.

The two arms are run from the *same deck text*: golden is that text executed by
LTspice, engine is the same text parsed and integrated by `engine/`. Nothing is
re-derived per arm, so a difference in a curve is a difference in the solver,
not in the bench.

Signals that a derivative or a KCL identity can supply are computed rather than
probed, so the deck stays minimal and both arms compute them identically::

    Io  = Vo / R_load
    Ic  = IL - Io          (capacitor current by KCL at the output node)
    Iin = -I(Vbus)         (bus source delivers; SPICE signs it the other way)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: Default to the headless backend so a helper called from a script does not
#: fail on a machine without Tk. An explicit ``MPLBACKEND`` still wins, so a
#: notebook keeps whatever it set.
os.environ.setdefault("MPLBACKEND", "Agg")

from common.plotting import solver_path

ROOT = Path(__file__).resolve().parent.parent

#: Signals plotted for every converter, with their axis labels and units.
SIGNALS: tuple[tuple[str, str, str], ...] = (
    ("Vo", "Output voltage", "V"),
    ("IL", "Inductor current", "A"),
    ("Id", "Switching-device current", "A"),
    ("Io", "Load current", "A"),
    ("Iin", "Input current", "A"),
    ("Vc", "Output-capacitor voltage", "V"),
    ("Ic", "Output-capacitor current", "A"),
)


@dataclass(slots=True)
class BenchArm:
    """One execution of a deck."""

    name: str
    time: np.ndarray
    signals: dict[str, np.ndarray]
    elapsed_s: float
    steps: int | None = None


def _as_float_array(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"expected a 1-D trace, got shape {array.shape}")
    return array


def _trace(traces: Mapping[str, Any], *names: str) -> np.ndarray | None:
    """First present trace among *names*; ``None`` when the deck lacks them."""
    for name in names:
        if name in traces:
            return _as_float_array(traces[name])
    return None


def derive_signals(traces: Mapping[str, Any], *,
                   r_load: float,
                   inductor: str = "I(Lout)",
                   freewheel: Sequence[str] = ("I(Dfw)",),
                   device_traces: Sequence[str] = ("I(Xdut.S_SW)",),
                   out: str = "V(vout)",
                   inductor_aliases: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """Reduce raw deck traces to the plotted signal set.

    ``Id`` is the switching-device current (``device_traces``). It is read
    directly when the deck
    exposes it, and otherwise taken as ``IL - I(freewheel)`` -- the same
    ``I(Lload) - I(Dclamp)`` identity the double-pulse bench uses, where the
    inductor current splits between the device and its freewheel path.
    """
    signals: dict[str, np.ndarray] = {}
    vo = _trace(traces, out)
    if vo is not None:
        signals["Vo"] = vo
        signals["Io"] = vo / float(r_load)
    il = _trace(traces, inductor, *inductor_aliases)
    if il is not None:
        signals["IL"] = il
    vc = _trace(traces, "V(vout_c)")
    if vc is not None:
        signals["Vc"] = vc
    ibus = _trace(traces, "I(Vbus)")
    if ibus is not None:
        signals["Iin"] = -ibus
    device_current = _trace(traces, *device_traces)
    if device_current is None and il is not None:
        fw = _trace(traces, *freewheel)
        if fw is not None:
            device_current = il - fw
    if device_current is not None:
        signals["Id"] = device_current
    if "IL" in signals and "Io" in signals:
        signals["Ic"] = signals["IL"] - signals["Io"]
    return signals


def run_golden(netlist_text: str, *, end_time: float,
               max_step: float) -> BenchArm:
    """Execute *netlist_text* in LTspice."""
    import time as _time

    from simulation.engine import SpiceEngine, TranDirective

    body = "\n".join(line for line in netlist_text.splitlines()
                     if not line.lower().startswith(".tran"))
    started = _time.perf_counter()
    result = SpiceEngine().run_transient(
        body, TranDirective(step_time=max_step, end_time=end_time,
                            max_step=max_step))
    elapsed = _time.perf_counter() - started
    traces = {k: np.asarray(v, dtype=float) for k, v in result.traces.items()
              if k != "time"}
    return BenchArm("golden", _as_float_array(result.get("time")), traces,
                    elapsed)


def run_engine(netlist_text: str, *, end_time: float,
               max_step: float) -> BenchArm:
    """Execute the same deck through the custom solver."""
    import time as _time

    from engine.ir.parse import read_deck
    from engine.solver.transient import solve_transient

    probe = ROOT / "reports" / "models" / "_bench_overlay.cir"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(netlist_text, encoding="ascii")
    try:
        circuit = read_deck(probe).circuit
        started = _time.perf_counter()
        result = solve_transient(circuit, engine="compiled",
                                 end_time=end_time, max_step=max_step,
                                 adaptive=True)
        elapsed = _time.perf_counter() - started
    finally:
        probe.unlink(missing_ok=True)
    traces = {k: np.asarray(v, dtype=float) for k, v in result.traces.items()
              if k != "time"}
    return BenchArm("engine", _as_float_array(result.traces["time"]), traces,
                    elapsed, result.steps)


def error_rows(golden: BenchArm, engine: BenchArm) -> list[dict[str, float]]:
    """Per-signal agreement between the arms, on the golden time grid.

    The engine is interpolated onto the reference grid *of the same deck*, so
    each row answers "how far is the engine from the reference at the same
    instant". Peak-normalised so a current that sits near zero does not produce
    a meaningless percentage.

    **``Id`` and ``Iin`` read high by construction.** The switching-device current contains
    a sub-picosecond closure -- an ideal switch closing at its threshold carries
    V/Ron for the ~1 ps the node takes to collapse -- and *which* sample lands
    inside that window depends on the step each arm took. Its peak-normalised
    RMSE is therefore not comparable with the smooth signals; read ``max_abs``
    and ``bias`` for it, and compare the shape rather than the percentage. The
    input current carries the same closure at the bus source.
    """
    rows: list[dict[str, float]] = []
    for key, label, unit in SIGNALS:
        if key not in golden.signals or key not in engine.signals:
            rows.append({"signal": key, "unit": unit, "status": 0.0})
            continue
        ref = golden.signals[key]
        test = np.interp(golden.time, engine.time, engine.signals[key])
        error = test - ref
        peak = float(np.max(np.abs(ref))) or 1.0
        rows.append({
            "signal": key, "unit": unit, "status": 1.0,
            "peak": peak,
            "rmse_pct": float(np.sqrt(np.mean(error ** 2)) / peak * 100.0),
            "max_abs": float(np.max(np.abs(error))),
            "bias": float(np.mean(error)),
        })
    return rows


def plot_bench(golden: BenchArm, engine: BenchArm, *, library: str, bench: str,
               title: str, filename: str, rows: Sequence[dict] | None = None
               ) -> Path:
    """Overlay every signal, golden against engine, and save one figure.

    Saved into ``figures/<device>/<tier>/`` -- the same plot names for every
    tier, so the folder a figure is in is the only thing that changes.
    """
    import matplotlib.pyplot as plt

    present = [(k, label, unit) for k, label, unit in SIGNALS
               if k in golden.signals and k in engine.signals]
    if not present:
        raise RuntimeError("neither arm exposes any plotted signal")
    fig, axes = plt.subplots(len(present), 1, figsize=(11, 2.1 * len(present)),
                             sharex=True, squeeze=False)
    for ax, (key, label, unit) in zip(axes[:, 0], present):
        ax.plot(golden.time * 1e6, golden.signals[key], lw=1.2,
                label="golden (LTspice)")
        ax.plot(engine.time * 1e6,
                np.interp(engine.time, engine.time, engine.signals[key]),
                lw=1.0, ls="--", label=f"engine ({engine.steps} steps)")
        ax.set_ylabel(f"{label} [{unit}]")
        ax.grid(alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    axes[-1, 0].set_xlabel("Time [us]")
    fig.suptitle(title)
    fig.tight_layout()
    path = solver_path(library, bench, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_error_table(golden: BenchArm, engine: BenchArm, *, library: str,
                     bench: str, title: str, filename: str,
                     rows: Sequence[dict]) -> Path:
    """Render the per-signal error table and the speed comparison as a figure."""
    import matplotlib.pyplot as plt

    shown = [r for r in rows if r.get("status")]
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * (len(shown) + 3) + 0.8))
    ax.axis("off")
    header = ["Signal", "Unit", "RMSE [% of peak]", "Max |error|", "Bias"]
    cells = [[r["signal"], r["unit"], f"{r['rmse_pct']:.2f}",
              f"{r['max_abs']:.4g}", f"{r['bias']:+.4g}"] for r in shown]
    speed = (golden.elapsed_s / engine.elapsed_s) if engine.elapsed_s else float("nan")
    footnote = (f"golden {golden.elapsed_s:.2f} s   engine {engine.elapsed_s:.2f} s   "
                f"speedup {speed:.2f}x" if engine.elapsed_s else
                f"golden {golden.elapsed_s:.2f} s   engine (timing unavailable)")
    table = ax.table(cellText=cells, colLabels=header, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    ax.set_title(f"{title}\n{footnote}", fontsize=10)
    fig.tight_layout()
    path = solver_path(library, bench, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _has(traces: Mapping[str, Any], names: Sequence[str]) -> bool:
    return any(name in traces for name in names)


def _id_definition(golden: Mapping[str, Any], engine: Mapping[str, Any],
                   device_traces: Sequence[str], freewheel: Sequence[str]
                   ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """How ``Id`` can be computed **identically** in both arms.

    LTspice does not save subcircuit-internal element currents, so a device
    trace such as ``I(Xdut.S_SW)`` exists in the engine arm and not in the
    golden one. Preferring it per arm silently compares a raw switch current -
    which carries the pico-second closure at full amplitude, 1.6 kA in the boost
    - against ``IL - I(freewheel)``, where the closure cancels, and reports the
    difference as solver error. It is not: it is two different definitions.

    The rule is therefore symmetric: use the device trace only when *both* arms
    expose it, otherwise use the ``IL - I(freewheel)`` identity the
    double-pulse bench already defines, otherwise report ``Id`` as uncompared
    rather than compare unlike quantities.
    """
    if device_traces and _has(golden, device_traces) and _has(engine, device_traces):
        return "device", tuple(device_traces), ()
    # The freewheel trace must be symmetric too. Choosing the first name present
    # *per arm* reintroduces the same fault: a synchronous buck exposes the
    # low-side switch current in the engine (peak 3.9 kA during the closure)
    # and not in the golden arm, which only saves the diode current.
    shared = tuple(name for name in freewheel
                   if name in golden and name in engine)
    if shared:
        return "IL-minus-freewheel", (), (shared[0],)
    return "unavailable", (), ()


def bench_report(netlist_text: str, *, library: str, bench: str, title: str,
                 end_time: float, max_step: float,
                 r_load: float, **derive_kwargs: Any) -> dict[str, Any]:
    """Run both arms on one deck and write the standard figure set.

    Writes, into ``figures/<device>/<tier>/``:

    * ``<slug>_overlay.png``   -- every plotted signal, both arms
    * ``<slug>_summary.png``   -- per-signal error table and the time ratio

    Returns the error rows and the two wall times, so a notebook can also print
    them as a dataframe.
    """
    golden_raw = run_golden(netlist_text, end_time=end_time, max_step=max_step)
    engine_raw = run_engine(netlist_text, end_time=end_time, max_step=max_step)
    id_mode, device_traces, freewheel = _id_definition(
        golden_raw.signals, engine_raw.signals,
        tuple(derive_kwargs.get("device_traces", ())),
        tuple(derive_kwargs.get("freewheel", ())))
    derive_kwargs = dict(derive_kwargs)
    derive_kwargs["device_traces"] = device_traces
    if freewheel:
        derive_kwargs["freewheel"] = freewheel
    golden = BenchArm(golden_raw.name, golden_raw.time,
                      derive_signals(golden_raw.signals, r_load=r_load,
                                     **derive_kwargs), golden_raw.elapsed_s)
    engine = BenchArm(engine_raw.name, engine_raw.time,
                      derive_signals(engine_raw.signals, r_load=r_load,
                                     **derive_kwargs), engine_raw.elapsed_s,
                      engine_raw.steps)
    rows = error_rows(golden, engine)
    overlay = plot_bench(golden, engine, library=library, bench=bench,
                         title=title, filename="overlay.png", rows=rows)
    summary = plot_error_table(golden, engine, library=library, bench=bench,
                               title=title, filename="summary.png", rows=rows)
    # The errors table is the bench's result, not a by-product of the figure:
    # write it beside the plots so a reader never has to re-run a simulation to
    # learn what the numbers were.
    import json as _json

    record = {
        "schema": "piecespice.bench_errors/1.0",
        "library": Path(library).name,
        "bench": bench,
        "title": title,
        "id_mode": id_mode,
        "walls": {"golden_s": golden.elapsed_s, "engine_s": engine.elapsed_s,
                  "speedup": (round(float(golden.elapsed_s) / float(engine.elapsed_s), 3)
                              if engine.elapsed_s else None)},
        "points": {"golden": int(len(golden.time)),
                   "engine": int(len(engine.time))},
        "engine_steps": engine.steps,
        "rows": rows,
    }
    target = Path(overlay).with_name("errors.json")
    target.write_text(_json.dumps(record, indent=2) + chr(10),
                      encoding="utf-8")

    return {"rows": rows, "overlay": overlay, "summary": summary,
            "errors": target,
            "golden_s": golden.elapsed_s, "engine_s": engine.elapsed_s,
            "steps": engine.steps, "id_mode": id_mode}
