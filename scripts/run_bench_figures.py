"""Write the converter figure set for every vendor.

One command produces the per-device, per-tier figures the notebooks describe:

    figures/<device>/<tier>/<bench>_overlay.png
    figures/<device>/<tier>/<bench>_summary.png

The golden arm is the deck executed by LTspice; the engine arm is the *same
deck text* run through `engine/`. Nothing is re-derived per arm, so a curve
difference is a solver difference.

    uv run python scripts/run_bench_figures.py                 # all vendors
    uv run python scripts/run_bench_figures.py epc2216        # one vendor
    uv run python scripts/run_bench_figures.py --tier tier2   # another tier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json                                                      # noqa: E402

from common.bench_plots import bench_report                       # noqa: E402

VENDORS = ("epc2216", "csd16412q5a", "cpm2-1200", "irfs7730pbf")


def buck_deck(vendor: str, tier: str):
    from simulation.testbenches.buck_converter import (
        build_converter_netlist, load_converter_config, resolve_converter_model)

    cfg = load_converter_config()
    model = resolve_converter_model(cfg, vendor, tier)
    text, _ = build_converter_netlist(model, config=cfg)
    period = 1.0 / float(cfg["conditions"]["f_sw_hz"])
    sim = cfg["conditions"]["simulation"]
    derive = dict(inductor="I(Lout)", inductor_aliases=("I(Lload)",),
                  freewheel=("I(Xls.S_SW)", "I(Dfw)"),
                  device_traces=("I(Xhs.S_SW)",))
    return (text, {"t_end_s": int(sim["cycles"]) * period,
                   "max_step_s": float(sim["max_step_fraction_of_period"]) * period},
            float(cfg["conditions"]["r_load_ohm"]), derive)


def boost_deck(vendor: str, tier: str):
    from simulation.testbenches.buck_converter import resolve_converter_model
    from simulation.testbenches.dcdc_converters import (build_netlist,
                                                        load_topology_config)

    cfg = load_topology_config("boost")
    model = resolve_converter_model(cfg, vendor, tier)
    text, schedule = build_netlist("boost", model, cfg)
    derive = dict(inductor="I(Lout)", freewheel=("I(Dfw)",),
                  device_traces=("I(Xdut.S_SW)",))
    return text, schedule, float(cfg["conditions"]["r_load_ohm"]), derive


BENCHES = (("buck", buck_deck), ("boost", boost_deck))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendors", nargs="*", default=list(VENDORS))
    parser.add_argument("--tier", default="tier4",
                        choices=("tier2", "tier3", "tier3_simplis", "tier4"))
    args = parser.parse_args()

    print(f"{'vendor':13s} {'bench':6s} {'golden':>7s} {'engine':>7s} "
          f"{'speed':>7s} {'steps':>7s}  worst signal")
    for vendor in args.vendors:
        for name, builder in BENCHES:
            try:
                text, schedule, r_load, derive = builder(vendor, args.tier)
                out = bench_report(
                    text, device=vendor, tier=args.tier,
                    title=f"{vendor} - {name} ({args.tier}) - golden vs engine",
                    slug=name, end_time=schedule["t_end_s"],
                    max_step=schedule["max_step_s"], r_load=r_load, **derive)
            except Exception as exc:                      # noqa: BLE001
                print(f"{vendor:13s} {name:6s} N/A - {type(exc).__name__}: "
                      f"{str(exc)[:80]}")
                continue
            record = {"vendor": vendor, "bench": name, "tier": args.tier,
                      "golden_s": out["golden_s"], "engine_s": out["engine_s"],
                      "steps": out["steps"],
                      "id_mode": out.get("id_mode"),
                      "speedup": (out["golden_s"] / out["engine_s"]
                                  if out["engine_s"] else None),
                      "signals": out["rows"]}
            (out["overlay"].parent / f"{name}_errors.json").write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding="ascii")
            rows = [r for r in out["rows"] if r.get("status")]
            worst = max(rows, key=lambda r: r["rmse_pct"]) if rows else None
            speed = out["golden_s"] / out["engine_s"] if out["engine_s"] else 0.0
            label = (f"{worst['signal']} {worst['rmse_pct']:.2f} %"
                     if worst else "-")
            print(f"{vendor:13s} {name:6s} {out['golden_s']:6.2f}s "
                  f"{out['engine_s']:6.2f}s {speed:6.2f}x {out['steps']:7d}  "
                  f"{label}")


if __name__ == "__main__":
    main()
