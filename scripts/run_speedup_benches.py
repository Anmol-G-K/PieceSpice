"""Measure wall-clock speedup on the three benches, arm against arm.

Three pairings, all of them *measured* on this machine, never inferred from one
another:

  i   golden vendor model in LTspice   vs golden vendor model in this engine
  ii  the T4_ann ROM in LTspice        vs the same ROM in this engine
  iii golden vendor model in LTspice   vs the T4_ann ROM in this engine

Bench by bench -- buck, boost, double pulse -- and vendor by vendor. Every row
carries both wall times, the point count of each arm, and the ratio computed
from those two numbers only.

Two rules this file exists to enforce:

* **A ratio is only reported when both walls were measured.** If the engine
  refuses a netlist it says so, with the exception, instead of substituting
  another pair.
* **Cross-model comparisons are labelled as such.** Pairing (iii) compares two
  different device models *and* two engines; its speedup is not a solver claim,
  and the JSON says so in the row.

    uv run python scripts/run_speedup_benches.py
    uv run python scripts/run_speedup_benches.py epc2216 --benches buck
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VENDORS = ("epc2216", "csd16412q5a", "cpm2-1200", "irfs7730pbf")
BENCHES = ("buck", "boost", "dpt")
OUT = ROOT / "reports" / "comparison" / "speedup_benches.json"


def _header_subckt(lib: Path) -> str:
    for line in lib.read_text(encoding="ascii", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0].lower() == ".subckt" and len(parts) > 1:
            return parts[1]
    raise ValueError(f"{lib}: no .subckt header")


def _ratio(num: float | None, den: float | None) -> dict:
    if num is None or den is None:
        return {"speedup": None, "status": "not_measured",
                "why": "one arm has no measured wall time"}
    if den <= 0:
        return {"speedup": None, "status": "not_measured",
                "why": f"denominator wall time {den!r} is not positive"}
    return {"speedup": round(num / den, 3), "status": "measured"}


def _engine_rom_arm(vendor: str, bench: str) -> dict:
    """The engine arm for a converter bench, built from the ROM's tables.

    The deck-text route cannot measure this arm: the emitted ANN library states
    its channel as a ``G ... VALUE={}`` expression, which the engine refuses by
    contract. ``engine.rom.bench`` builds the same topology from the ROM, which
    is how the DPT bench has always worked.
    """
    import time as _time

    import yaml as _yaml

    from engine.rom import solver_rom
    from engine.rom.bench import (BoostConditions, BuckConditions, boost,
                                  buck)
    from engine.solver.transient import solve_transient

    rom = solver_rom(vendor, basis="t4ann")

    def pick(cond: dict, *names, default):
        for name in names:
            if cond.get(name) is not None:
                return float(cond[name])
        return default

    if bench == "buck":
        cfg = _yaml.safe_load((ROOT / "config" / "converter.yaml")
                              .read_text(encoding="utf-8"))
        cond = cfg["conditions"]
        sim = cond.get("simulation") or {}
        conditions = BuckConditions(
            vbus=pick(cond, "vbus_v", "vbus", default=12.0),
            vgs_on=pick(cond, "vgs_on_v", "vgs_on", default=5.0),
            duty=pick(cond, "duty", default=0.45),
            f_sw=pick(cond, "f_sw_hz", "f_sw", default=200e3),
            l_h=pick(cond, "l_h", default=10e-6),
            c_out_f=pick(cond, "c_out_f", default=22e-6),
            r_load=pick(cond, "r_load_ohm", "r_load", default=5.0),
            edge_time=pick(cond, "edge_time_s", "edge_time", default=20e-9),
            cycles=int(pick(sim, "cycles", default=20)),
            max_step_fraction=pick(sim, "max_step_fraction_of_period",
                                   default=1 / 200.0),
            dcr_ohm=pick(cond, "inductor_dcr_ohm", default=0.006),
            esr_ohm=float((cond.get("output_filter") or {}).get("esr_ohm", 0.004)),
        )
        circuit = buck(rom, conditions)
    else:
        cfg = _yaml.safe_load((ROOT / "config" / "converter_boost.yaml")
                              .read_text(encoding="utf-8"))
        cond = cfg["conditions"]
        sim = cond.get("simulation") or {}
        conditions = BoostConditions(
            vbus=pick(cond, "vbus_v", "vin_v", "vbus", default=12.0),
            vgs_on=pick(cond, "vgs_on_v", "vgs_on", default=5.0),
            duty=pick(cond, "duty", "d", default=0.52),
            f_sw=pick(cond, "f_sw_hz", "f_sw", default=200e3),
            l_h=pick(cond, "l_h", "l_in_h", default=22e-6),
            c_out_f=pick(cond, "c_out_f", default=22e-6),
            r_load=pick(cond, "r_load_ohm", "r_load", default=12.0),
            edge_time=pick(cond, "edge_time_s", "edge_time", default=20e-9),
            cycles=int(pick(sim, "cycles", default=20)),
            max_step_fraction=pick(sim, "max_step_fraction_of_period",
                                   default=1 / 200.0),
            dcr_ohm=pick(cond, "inductor_dcr_ohm", default=0.006),
            esr_ohm=float((cond.get("output_filter") or {}).get("esr_ohm", 0.004)),
        )
        circuit = boost(rom, conditions)

    # Warm the JIT before timing: the first solve of a new circuit shape
    # compiles, and it was being charged to whichever vendor ran first.
    solve_transient(circuit, engine="compiled")
    started = _time.perf_counter()
    result = solve_transient(circuit, engine="compiled")
    wall = _time.perf_counter() - started
    return {"wall_s": round(wall, 4), "points": int(len(result.get("time"))),
            "steps": result.steps, "vout_v": round(float(result.voltage("vout")[-1]), 4)}


def _arm_runner():
    from common.bench_plots import run_engine, run_golden
    return run_golden, run_engine


def _deck(vendor: str, bench: str, tier: str | None,
          lib: Path | None = None) -> tuple[str, float, float, float]:
    """Bench deck text plus end time, max step and load resistance."""
    from simulation.testbenches.buck_converter import (build_converter_netlist,
                                                       load_converter_config,
                                                       resolve_converter_model,
                                                       resolve_golden_model)
    from simulation.testbenches.dcdc_converters import (build_netlist,
                                                        load_topology_config)

    # ``tier=None`` is the golden vendor model, resolved through the config's
    # own port mapping. Passing the vendor library through the emitted-model
    # override does not work: vendor subcircuits name their pins 1/2/3.
    override = ({} if lib is None
                else {"library_path": lib, "subcircuit_name": _header_subckt(lib)})
    if bench == "buck":
        cfg = load_converter_config()
        model = (resolve_golden_model(cfg, vendor) if tier is None
                 else resolve_converter_model(cfg, vendor, "tier4", **override))
        text, _ = build_converter_netlist(model, config=cfg)
        period = 1.0 / float(cfg["conditions"]["f_sw_hz"])
        sim = cfg["conditions"]["simulation"]
        return (text, int(sim["cycles"]) * period,
                float(sim["max_step_fraction_of_period"]) * period,
                float(cfg["conditions"]["r_load_ohm"]))
    cfg = load_topology_config("boost")
    model = (resolve_golden_model(cfg, vendor) if tier is None
             else resolve_converter_model(cfg, vendor, "tier4", **override))
    text, schedule = build_netlist("boost", model, cfg)
    return (text, schedule["t_end_s"], schedule["max_step_s"],
            float(cfg["conditions"]["r_load_ohm"]))


def measure_bench(vendor: str, bench: str, golden_lib: Path, ann_lib: Path) -> dict:
    run_golden, run_engine = _arm_runner()
    rows: dict[str, dict] = {}

    for label, tier, lib in (("golden", None, golden_lib),
                             ("t4ann", "tier4", ann_lib)):
        text, end_time, max_step, _ = _deck(vendor, bench, tier, lib)
        entries: dict[str, dict] = {}
        # LTspice arm.
        try:
            started = time.perf_counter()
            arm = run_golden(text, end_time=end_time, max_step=max_step)
            entries["ltspice"] = {
                "wall_s": round(float(getattr(arm, "elapsed_s", 0.0)
                                      or time.perf_counter() - started), 4),
                "points": int(len(arm.time)),
            }
        except Exception as exc:                          # noqa: BLE001
            entries["ltspice"] = {"wall_s": None, "status": "failed",
                                  "why": f"{type(exc).__name__}: {str(exc)[:120]}"}
        # Engine arm. For the ROM the table route is the only one that can
        # work; for the golden vendor netlist, parsing the deck is attempted so
        # the refusal is recorded from an actual run rather than assumed.
        try:
            if label == "t4ann":
                entries["engine"] = _engine_rom_arm(vendor, bench)
                rows[label] = entries
                continue
            started = time.perf_counter()
            arm = run_engine(text, end_time=end_time, max_step=max_step)
            entries["engine"] = {
                "wall_s": round(float(getattr(arm, "elapsed_s", 0.0)
                                      or time.perf_counter() - started), 4),
                "points": int(len(arm.time)),
            }
        except Exception as exc:                          # noqa: BLE001
            entries["engine"] = {"wall_s": None, "status": "refused",
                                 "why": f"{type(exc).__name__}: {str(exc)[:120]}"}
        rows[label] = entries

    def wall(model: str, arm: str) -> float | None:
        return (rows.get(model, {}).get(arm) or {}).get("wall_s")

    golden_lt = wall("golden", "ltspice")
    ann_lt = wall("t4ann", "ltspice")
    golden_eng = wall("golden", "engine")
    ann_eng = wall("t4ann", "engine")

    speedups = {
        "i_golden_engine_vs_golden_ltspice": {
            **_ratio(golden_lt, golden_eng),
            "compares": "same vendor model, two engines",
        },
        "ii_t4ann_engine_vs_t4ann_ltspice": {
            **_ratio(ann_lt, ann_eng),
            "compares": "same ROM, two engines -- the solver claim",
        },
        "iii_t4ann_engine_vs_golden_ltspice": {
            **_ratio(golden_lt, ann_eng),
            "compares": ("different device models and different engines; "
                         "a bench-level number, not a solver claim"),
            "note": ("the models are not interchangeable: the golden arm is the "
                     "vendor netlist, the engine arm is the T4_ann ROM"),
        },
    }
    return {"arms": rows, "speedups": speedups}


def measure_dpt(vendor: str) -> dict:
    """DPT walls come from the three-arm record, not from a re-run."""
    from pipeline.solver_gate import record_path

    path = record_path(vendor, basis="t4ann")
    if not path.is_file():
        return {"status": "not_measured",
                "why": f"{path.relative_to(ROOT)} is missing"}
    record = json.loads(path.read_text(encoding="utf-8"))
    arms = record.get("arms") or {}

    def wall(name: str) -> float | None:
        block = arms.get(name) or {}
        value = block.get("wall_s")
        return float(value) if isinstance(value, (int, float)) else None

    golden = wall("golden")
    rom_lt = wall("rom_ltspice")
    solver = wall("solver")
    return {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "arms": {
            "golden": {"wall_s": golden,
                       "points": (arms.get("golden") or {}).get("points")},
            "t4ann_ltspice": {"wall_s": rom_lt,
                              "points": (arms.get("rom_ltspice") or {}).get("points")},
            "t4ann_engine": {"wall_s": solver,
                             "points": (arms.get("solver") or {}).get("points")},
        },
        "speedups": {
            "i_golden_engine_vs_golden_ltspice": {
                "speedup": None, "status": "not_measured",
                "why": ("the golden vendor netlist is outside the engine's "
                        "closed envelope, so there is no golden-in-engine arm "
                        "on this bench"),
                "compares": "same vendor model, two engines",
            },
            "ii_t4ann_engine_vs_t4ann_ltspice": {
                **_ratio(rom_lt, solver),
                "compares": "same ROM, two engines -- the solver claim",
            },
            "iii_t4ann_engine_vs_golden_ltspice": {
                **_ratio(golden, solver),
                "compares": ("different device models and different engines; "
                             "a bench-level number, not a solver claim"),
            },
        },
    }


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendors", nargs="*", default=list(VENDORS))
    parser.add_argument("--benches", nargs="*", default=list(BENCHES))
    args = parser.parse_args()

    payload: dict = {
        "schema": "piecespice.speedup_benches/1.0",
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"platform": sys.platform},
        "definition": {
            "speedup": "wall time of the left arm / wall time of the right arm",
            "wall_time": ("process wall clock for the whole run, one execution; "
                          "no repetition and no median, so a single slow run "
                          "moves the number"),
            "caveat": ("the LTspice arm carries process start-up; the engine "
                       "arm does not, which flatters the engine on short runs"),
            "circuit_parity": ("buck and boost: the LTspice arm runs the "
                               "emitted deck (inductor DCR, output ESR, "
                               "configured diode model); the engine arm builds "
                               "the same topology from the ROM but without DCR "
                               "or ESR, so it is a lighter circuit. The ratio "
                               "is a bench-level figure, not a like-for-like "
                               "solver claim."),
        },
        "benches": {},
    }

    for bench in args.benches:
        payload["benches"][bench] = {}
        for vendor in args.vendors:
            cfg = yaml.safe_load((ROOT / "config" / "inputs"
                                  / f"{vendor}.yaml").read_text(encoding="utf-8"))
            golden_lib = ROOT / cfg["library"]
            ann_lib = ROOT / "reports" / "models" / f"{vendor}_PIECESPICE_T4_ann.lib"
            started = time.perf_counter()
            try:
                if bench == "dpt":
                    result = measure_dpt(vendor)
                else:
                    result = measure_bench(vendor, bench, golden_lib, ann_lib)
                result["elapsed_s"] = round(time.perf_counter() - started, 1)
            except Exception as exc:                      # noqa: BLE001
                result = {"status": "failed",
                          "why": f"{type(exc).__name__}: {str(exc)[:160]}"}
            payload["benches"][bench][vendor] = result
            try:
                row = result["speedups"]
                summary = "  ".join(
                    f"{k.split('_')[0]}={v['speedup']}x"
                    if v.get("speedup") else f"{k.split('_')[0]}=N/A"
                    for k, v in row.items())
            except Exception:                             # noqa: BLE001
                summary = str(result.get("why", "no result"))[:70]
            print(f"{bench:6s} {vendor:13s} {summary}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
