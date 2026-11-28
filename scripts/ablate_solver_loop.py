"""A stable per-step micro-benchmark for the compiled kernel.

Why this exists: the recorded ``us_per_step`` swings between runs because the CPU
boost state changes mid-session (17 us/step and 60 us/step have both been seen
for the same deck). A single before/after pair is therefore not evidence. This
script warms the JIT, repeats, and reports the **median with its spread**, so an
optimisation is judged against a number taken back-to-back with it in the same
process and the same boost state.

    uv run python scripts/ablate_solver_loop.py            # baseline
    uv run python scripts/ablate_solver_loop.py --repeat 15

It measures the *fixed-step* arm: the error control's step choices would
otherwise change the work per interval and blur the per-step comparison.
"""

from __future__ import annotations

import argparse
import statistics
import time

from engine.harness.comparison import _conditions, _load_config
from engine.rom import solver_rom
from engine.rom.bench import DptConditions, dpt
from engine.solver.transient import solve_transient

#: Fixed step for the benchmark. 2 ns is the DPT deck ceiling and gives about
#: 7,000 steps: few enough to repeat, many enough that the per-step figure is
#: not dominated by the one-off call and plan overhead. 200 ns gave 70 steps and
#: a 264 us/step reading that measured the overhead rather than the loop.
BENCH_STEP_S = 2e-9


def _circuit(vendor: str = "epc2216", basis: str = "t4ann"):
    cond = _conditions(_load_config(vendor))
    rom = solver_rom(vendor, basis)
    fields = DptConditions.__dataclass_fields__
    kwargs = {k: cond[k] for k in (
        "vbus", "vgs_on", "i_load_target", "l_load", "t1_on", "t1_width",
        "t2_on", "t2_width", "edge_time", "t_end", "max_step") if k in fields}
    if "temperature_c" in fields:
        kwargs["temperature_c"] = cond["temperature"]
    return dpt(rom, DptConditions(**kwargs)), cond["t_end"]


def measure(repeats: int = 9, vendor: str = "epc2216") -> dict:
    circuit, t_end = _circuit(vendor)
    # Warm the JIT and the plan caches; the first call pays compilation.
    solve_transient(circuit, engine="compiled", end_time=t_end,
                    max_step=BENCH_STEP_S)
    per_step: list[float] = []
    steps = 0
    for _ in range(repeats):
        started = time.perf_counter()
        result = solve_transient(circuit, engine="compiled", end_time=t_end,
                                 max_step=BENCH_STEP_S)
        wall = time.perf_counter() - started
        steps = int(result.steps)
        per_step.append(wall / steps * 1e6)
    return {
        "vendor": vendor,
        "step_s": BENCH_STEP_S,
        "steps": steps,
        "repeats": repeats,
        "median_us": statistics.median(per_step),
        "min_us": min(per_step),
        "max_us": max(per_step),
        "runs": [round(v, 3) for v in per_step],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--vendor", default="epc2216")
    args = parser.parse_args()
    r = measure(args.repeat, args.vendor)
    print(f"{r['vendor']}  {r['steps']:,} steps at {r['step_s'] * 1e9:g} ns, "
          f"{r['repeats']} repeats")
    print(f"  median {r['median_us']:.3f} us/step   "
          f"min {r['min_us']:.3f}   max {r['max_us']:.3f}   "
          f"spread {100.0 * (r['max_us'] - r['min_us']) / r['median_us']:.1f} %")
    print(f"  runs {r['runs']}")


if __name__ == "__main__":
    main()
