"""Generate every figure set into the library-keyed layout.

    figures/extraction/<vendor>/curve<N>_*.png
    figures/rom/<library stem>/curves/…            golden vs that emitted ROM
    figures/rom/<library stem>/dpt/overlay.png …
    figures/solver/<library stem>/{dpt,buck,boost}/overlay.png|summary.png|errors.json

Folder names are the emitted ``.lib`` stem, so a folder cannot disagree with the
artifact it holds. Each figure set is written with the same file names inside
its bench folder, so two folders are compared by name alone.

    uv run python scripts/run_all_figures.py                  # every vendor
    uv run python scripts/run_all_figures.py epc2216         # one vendor
    uv run python scripts/run_all_figures.py --skip-solver    # curves only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.plotting import extraction_path, rom_path       # noqa: E402

VENDORS = ("epc2216", "csd16412q5a", "cpm2-1200", "irfs7730pbf")

#: Tier registry keys that emit a library, in the order they are reported.
TIERS = ("tier2", "tier3", "tier3_simplis", "tier4")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _family_x(conditions: dict, points: int) -> np.ndarray:
    top = float(conditions.get("Vds_sweep_max", 0.0)) or 1.0
    return np.linspace(0.0, top, int(points or 101))


def extraction_figures(vendor: str) -> list[Path]:
    """One figure per extracted curve file, straight from ``config/outputs``.

    No simulation: these are the measured curve families the pipeline recorded.
    """
    plt = _mpl()
    out: list[Path] = []
    source = ROOT / "config" / "outputs" / vendor
    if not source.is_dir():
        return out
    for path in sorted(source.glob("curve*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        families = data.get("extracted") or {}
        if not families:
            continue
        cond = data.get("conditions_used") or {}
        x = _family_x(cond, cond.get("Vds_points", 101))
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for key, values in families.items():
            label = key.replace("curve_id_", "").replace("_", " ")
            # Curve files mix families (flat lists) with scalars and, for the
            # capacitance and gate-charge curves, richer records. Plot what is
            # a flat numeric series and skip the rest -- a scalar has no plot.
            try:
                y = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                continue
            if y.ndim != 1 or y.size < 2:
                continue
            xa = x[: y.size] if y.size <= x.size else np.linspace(x[0], x[-1],
                                                                   y.size)
            ax.plot(xa, y, lw=1.3, label=label)
        ax.set_xlabel("Vds [V]")
        ax.set_ylabel("Current / capacitance [SI]")
        ax.set_title(f"{vendor} - {data.get('testbench', path.stem)}")
        ax.grid(alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        target = extraction_path(vendor, path.stem + ".png")
        fig.savefig(target, dpi=300, bbox_inches="tight")
        plt.close(fig)
        out.append(target)
    return out


def rom_curve_figures(vendor: str, tier: str) -> list[Path]:
    """Golden vs an emitted ROM, from the recorded full-sweep comparison.

    Only bases the pipeline recorded curve arrays for can be plotted; anything
    else is reported as not measured rather than drawn from a summary number.
    """
    plt = _mpl()
    from pipeline.registry import lib_path

    try:
        library = Path(lib_path(vendor, int(tier[4]) if tier.startswith("tier")
                                else 3,
                                {"tier2": "v1", "tier3": "v1",
                                 "tier3_simplis": "simplis",
                                 "tier4": "v1"}[tier]))
    except Exception:
        return []
    record = (ROOT / "reports" / "comparison" / vendor
              / "full_sweep_curves.json")
    if not record.is_file() or tier != "tier2":
        return []                       # other tiers record summaries only

    data = json.loads(record.read_text(encoding="utf-8"))
    key = "tier2_a"
    fig, ax = plt.subplots(figsize=(7.5, 5))
    plotted = 0
    for name, block in data.items():
        if not isinstance(block, dict) or "golden_a" not in block:
            continue
        x = np.asarray(block["vds"], dtype=float)
        ax.plot(x, np.asarray(block["golden_a"], dtype=float), lw=1.2,
                color="tab:blue", alpha=0.75,
                label="golden" if plotted == 0 else None)
        if key in block:
            ax.plot(x, np.asarray(block[key], dtype=float), lw=1.0, ls="--",
                    color="tab:orange", alpha=0.9,
                    label=tier if plotted == 0 else None)
        plotted += 1
    if not plotted:
        return []
    ax.set_xlabel("Vds [V]")
    ax.set_ylabel("Id [A]")
    ax.set_title(f"{vendor} - curve 1 family, golden vs {tier}")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    target = rom_path(library, "curves", "curve1_output_characteristics.png")
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [target]


def solver_figures(vendor: str) -> list[Path]:
    """Converter benches: golden vs engine, every signal, plus the error table."""
    from common.bench_plots import bench_report
    from simulation.testbenches.buck_converter import (
        build_converter_netlist, load_converter_config, resolve_converter_model)
    from simulation.testbenches.dcdc_converters import (build_netlist,
                                                        load_topology_config)
    from pipeline.registry import lib_path

    out: list[Path] = []

    cfg = load_converter_config()
    model = resolve_converter_model(cfg, vendor, "tier4")
    text, _ = build_converter_netlist(model, config=cfg)
    period = 1.0 / float(cfg["conditions"]["f_sw_hz"])
    sim = cfg["conditions"]["simulation"]
    report = bench_report(
        text, library=Path(lib_path(vendor, 4, "v1")), bench="buck",
        title=f"{vendor} - buck (Tier-4) - golden vs engine",
        end_time=int(sim["cycles"]) * period,
        max_step=float(sim["max_step_fraction_of_period"]) * period,
        r_load=float(cfg["conditions"]["r_load_ohm"]),
        inductor="I(Lout)", inductor_aliases=("I(Lload)",),
        freewheel=("I(Xls.S_SW)", "I(Dfw)"),
        device_traces=("I(Xhs.S_SW)",))
    out += [report["overlay"], report["summary"]]

    cfg = load_topology_config("boost")
    model = resolve_converter_model(cfg, vendor, "tier4")
    text, schedule = build_netlist("boost", model, cfg)
    report = bench_report(
        text, library=Path(lib_path(vendor, 4, "v1")), bench="boost",
        title=f"{vendor} - boost (Tier-4) - golden vs engine",
        end_time=schedule["t_end_s"], max_step=schedule["max_step_s"],
        r_load=float(cfg["conditions"]["r_load_ohm"]),
        inductor="I(Lout)", freewheel=("I(Dfw)",),
        device_traces=("I(Xdut.S_SW)",))
    out += [report["overlay"], report["summary"]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendors", nargs="*", default=list(VENDORS))
    parser.add_argument("--skip-solver", action="store_true")
    args = parser.parse_args()

    for vendor in args.vendors:
        made = extraction_figures(vendor)
        print(f"{vendor:13s} extraction  {len(made):2d} figure(s)")
        # ROM curve and DPT figures are owned by scripts/run_rom_figures.py,
        # which measures every emitted library. Writing them here as well would
        # give one file two producers and let them drift apart.
        if args.skip_solver:
            continue
        try:
            made = solver_figures(vendor)
            print(f"{'':13s} solver       {len(made):2d} figure(s)")
        except Exception as exc:                      # noqa: BLE001
            print(f"{'':13s} solver       N/A - {type(exc).__name__}: "
                  f"{str(exc)[:70]}")


if __name__ == "__main__":
    main()
