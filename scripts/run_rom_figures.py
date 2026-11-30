"""Generate the per-tier ROM comparison figures: curves and double pulse.

    figures/rom/<library stem>/curves/curve1_output_characteristics.png|.json
    figures/rom/<library stem>/dpt/overlay.png|metrics.json

Every emitted library is measured against the **same** golden vendor model, on
the same sweeps, so the folders differ only by the ROM under test. Nothing is
inferred: a tier whose simulation fails is reported as failed and left without
a figure rather than drawn from a summary number.

    uv run python scripts/run_rom_figures.py                # all vendors
    uv run python scripts/run_rom_figures.py epc2216 --only T3
    uv run python scripts/run_rom_figures.py --skip-dpt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VENDORS = ("epc2216", "csd16412q5a", "cpm2-1200", "irfs7730pbf")

#: Stems as emitted. The UROM pair is spelled PIECSPICE by the emitter.
STEM_SUFFIXES = ("_PIECESPICE_T2", "_PIECESPICE_T3", "_PIECESPICE_T3_simplis",
                 "_PIECESPICE_T4", "_PIECESPICE_T4_ann",
                 "_PIECSPICE_UROM", "_PIECSPICE_UROM_ann_trap-default")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _rom_subckt(lib: Path) -> str | None:
    for line in lib.read_text(encoding="ascii", errors="ignore").splitlines():
        match = re.match(r"\s*\.subckt\s+(\S+)", line, re.IGNORECASE)
        if match:
            return match.group(1)
    return None


def _pins_header(lib: Path) -> list[str]:
    for line in lib.read_text(encoding="ascii", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0].lower() == ".subckt" and len(parts) > 2:
            return parts[2:]
    return []


def _sweep_multipin(vendor: str, lib: Path, pins: list[str]) -> list[tuple]:
    """Curve-1 sweep for a library with more than three ports.

    Every port past the second must be driven; an undriven one makes LTspice
    abort (this is the CPM2 ``Tj`` defect VM-10). Extra ports are held at 25,
    which is degrees Celsius for a ``Tj`` port and harmless for a signal port.
    """
    from simulation.engine import DCDirective, SpiceEngine
    from simulation.netlist_text import NetlistBuilder
    from pipeline.fitting import load_input, load_output
    import numpy as _np

    cfg = load_input(vendor)
    cond = cfg["conditions"]
    c1 = load_output(vendor, "curve1_output_characteristics")["extracted"]
    prefix = "curve_id_vgs_"
    keys = sorted((float(k[len(prefix):-2]), k)
                  for k in c1 if k.startswith(prefix))
    top = float(cond["Vds_sweep_max"])
    grid = _np.linspace(0.0, top, 41)
    engine = SpiceEngine()
    subckt = _rom_subckt(lib)
    rows = []
    for vgs_val, key in keys:
        y_golden = _np.asarray(c1[key], dtype=float)
        g_x = _np.linspace(0.0, top, len(y_golden))
        nb = NetlistBuilder(f"c_{vgs_val:g}")
        nb.include(lib)
        nb.v_dc("gs", "gate", "0", vgs_val)
        nb.v_dc("sweep_src", "vdswp", "0", 0.0)
        nb.r("load", "vdswp", "d", 1e-6)
        nb.r("rsense", "s", "0", 1e-6)
        nodes = ["d", "gate", "s"]
        for idx, port in enumerate(pins[3:], start=1):
            node = f"extra{idx}"
            nb.v_dc(f"extra{idx}", node, "0", 25.0)
            nodes.append(node)
        nb.x_instance("m1", subckt, nodes)
        text = nb.render().replace("Vsweep_src", "Vds_sweep_el")
        directive = DCDirective(source_name="Vds_sweep_el", start=0.0,
                                stop=top, step=top / (grid.size - 1))
        result = engine.run_dc_sweep(text, directive)
        raw = result.traces.get("V(d)")
        vd = _np.asarray(raw if raw is not None
                         else result.get(result.sweep_var), dtype=float)
        i = _np.abs(_np.asarray(result.get("I(Vds_sweep_el)")))
        order = _np.argsort(vd)
        rows.append((vgs_val, grid, _np.interp(grid, g_x, y_golden),
                     _np.interp(grid, vd[order], i[order])))
    return rows


def curve_panels(vendor: str, lib: Path) -> dict:
    """Golden vs one emitted ROM over the curve-1 Vgs family."""
    from pipeline.fitting import compare_tier2_vs_golden_full

    pins = _pins_header(lib)
    if len(pins) > 3:
        rows = _sweep_multipin(vendor, lib, pins)
    else:
        rows = compare_tier2_vs_golden_full(vendor, lib_path=lib,
                                            subckt_name=_rom_subckt(lib))
    if not rows:
        raise RuntimeError("no sweep rows returned")

    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    record = {"vendor": vendor, "library": lib.name, "curves": []}
    first = True
    for vgs, vds, golden, rom in rows:
        ax.plot(vds, golden, lw=1.4, color="tab:blue", alpha=0.85,
                label="golden" if first else None)
        ax.plot(vds, rom, lw=1.1, ls="--", color="tab:orange", alpha=0.9,
                label=lib.stem if first else None)
        first = False
        span = float(np.ptp(golden)) or 1.0
        rel = float(np.sqrt(np.mean((rom - golden) ** 2)) / span * 100.0)
        record["curves"].append({
            "vgs_v": float(vgs), "vds_v": vds.tolist(),
            "golden_a": golden.tolist(), "rom_a": rom.tolist(),
            "rel_rmse_pct_span": round(rel, 4),
        })

    errs = [c["rel_rmse_pct_span"] for c in record["curves"]]
    record["mean_rel_rmse_pct_span"] = round(float(np.mean(errs)), 4)
    record["worst_rel_rmse_pct_span"] = round(float(np.max(errs)), 4)
    ax.set_xlabel("Vds [V]")
    ax.set_ylabel("Id [A]")
    ax.set_title(f"{vendor} - curve 1 family: golden vs {lib.stem}\n"
                 f"mean relay error {record['mean_rel_rmse_pct_span']:.2f} % "
                 f"(span-normalised), worst {record['worst_rel_rmse_pct_span']:.2f} %")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    return {"figure": fig, "record": record}


def dpt_panels(vendor: str, lib: Path) -> dict:
    """Golden vs one emitted ROM on the double-pulse bench, both in LTspice."""
    from engine.harness.comparison import (_compare, _conditions, _load_config,
                                           _ltspice_arm, _pin_roles,
                                           _rom_subcircuit)

    cfg = _load_config(vendor)
    cond = _conditions(cfg)
    semantic = dict(cfg["pins"].get("pin_order_semantic", {}))
    golden_lib = ROOT / cfg["library"]
    golden = _ltspice_arm("golden", golden_lib, cfg["subcircuit"],
                          _pin_roles(golden_lib, cfg["subcircuit"], semantic),
                          cond, repeats=1)
    rom_sub, rom_pins = _rom_subcircuit(lib)
    rom = _ltspice_arm("rom", lib, rom_sub, rom_pins, cond, repeats=1)
    comparison = _compare(golden, rom)

    plt = _mpl()
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    for ax, (field, label) in zip(axes, (("v_ds", "Vds [V]"), ("i_d", "Id [A]"),
                                         ("v_gs", "Vgs [V]"))):
        ax.plot(golden.time * 1e6, getattr(golden, field), lw=1.3,
                color="tab:blue", label="golden")
        ax.plot(rom.time * 1e6, getattr(rom, field), lw=1.1, ls="--",
                color="tab:orange", label=lib.stem)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    axes[0].set_title(f"{vendor} - double pulse: golden vs {lib.stem}")
    axes[-1].set_xlabel("Time [us]")
    fig.tight_layout()
    record = {"vendor": vendor, "library": lib.name, "comparison": comparison,
              "golden_points": golden.points, "rom_points": rom.points}
    return {"figure": fig, "record": record}


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def main() -> None:
    from common.plotting import rom_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendors", nargs="*", default=list(VENDORS))
    parser.add_argument("--only", default="", help="substring filter on stems")
    parser.add_argument("--skip-curves", action="store_true")
    parser.add_argument("--skip-dpt", action="store_true")
    args = parser.parse_args()

    failures = []
    for vendor in args.vendors:
        for suffix in STEM_SUFFIXES:
            stem = f"{vendor}{suffix}"
            if args.only and args.only.lower() not in suffix.lower():
                continue
            lib = ROOT / "reports" / "models" / f"{stem}.lib"
            if not lib.is_file():
                print(f"{stem:44s} no library")
                continue
            if not args.skip_curves and suffix == "_PIECESPICE_T4":
                record = {
                    "vendor": vendor, "library": lib.name,
                    "curve_comparison": "not_applicable",
                    "reason": ("Tier-4 is an ideal switch: it carries no "
                               "Id(Vgs,Vds) channel, so a curve-1 sweep of it "
                               "does not measure fidelity. The DPT comparison "
                               "is its measurement; the T4_ann basis does have "
                               "a channel and is compared here."),
                }
                target = rom_path(lib, "curves", "curves.json")
                target.write_text(json.dumps(record, indent=2), encoding="utf-8")
                stale = rom_path(lib, "curves",
                                 "curve1_output_characteristics.png")
                if stale.is_file():
                    stale.unlink()
                print(f"{stem:44s} curves N/A (ideal switch, no channel)")
            elif not args.skip_curves:
                try:
                    built = curve_panels(vendor, lib)
                    png = rom_path(lib, "curves",
                                   "curve1_output_characteristics.png")
                    built["figure"].savefig(png, dpi=300, bbox_inches="tight")
                    _mpl().close(built["figure"])
                    rom_path(lib, "curves", "curves.json").write_text(
                        json.dumps(_jsonable(built["record"]), indent=2) + "\n",
                        encoding="utf-8")
                    r = built["record"]
                    print(f"{stem:44s} curves {r['mean_rel_rmse_pct_span']:6.2f} %"
                          f"  worst {r['worst_rel_rmse_pct_span']:6.2f} %")
                except Exception as exc:                       # noqa: BLE001
                    failures.append((stem, "curves", f"{type(exc).__name__}: "
                                                     f"{str(exc)[:60]}"))
                    print(f"{stem:44s} curves FAILED {type(exc).__name__}")
            if not args.skip_dpt:
                try:
                    built = dpt_panels(vendor, lib)
                    png = rom_path(lib, "dpt", "overlay.png")
                    built["figure"].savefig(png, dpi=300, bbox_inches="tight")
                    _mpl().close(built["figure"])
                    rom_path(lib, "dpt", "metrics.json").write_text(
                        json.dumps(_jsonable(built["record"]), indent=2) + "\n",
                        encoding="utf-8")
                    print(f"{'':44s} dpt    ok ({built['record']['rom_points']} pts)")
                except Exception as exc:                       # noqa: BLE001
                    failures.append((stem, "dpt", f"{type(exc).__name__}: "
                                                  f"{str(exc)[:60]}"))
                    print(f"{'':44s} dpt    FAILED {type(exc).__name__}")

    if failures:
        print("\nnot generated (left without a figure rather than drawn from a"
              " summary number):")
        for stem, section, why in failures:
            print(f"  {stem} {section}: {why}")


if __name__ == "__main__":
    main()
