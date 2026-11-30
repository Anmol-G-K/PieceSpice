"""Boost and flyback converter benches.

Both follow the buck bench's contract: the operating point lives in
``config/converter_<topology>.yaml``, the emitter carries no defaults, and a
missing key fails closed. The numbers that matter are the same three the buck
reports -- ``Vout``, ``I_L`` and ``efficiency`` -- measured as *time-weighted*
averages over the settling window, because a sample average over solver steps
over-weights the sub-picosecond samples the step control takes through a switch
closure.

Topology notes that change the netlist, not just the numbers:

* **Boost** -- the device is the low-side switch and the rectifier is an ideal
  diode in the deck, because a boost's output diode is not part of the vendor
  model. The device current is ``I(Lout) - I(Dfw)``: the inductor current splits
  between switch and rectifier, so the same identity the double-pulse bench uses
  applies.
* **Flyback** -- needs a *coupled* inductor. The solver's envelope declares a
  linear inductor and nothing that couples two of them, so the solver declines
  this deck and ``engine/fallback.py`` routes it to the external engine. That is
  the designed outcome: an uncoupled pair would model a different circuit.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from simulation.testbenches.buck_converter import (
    ConverterConfigError,
    ConverterModelError,
    _x_line,
    resolve_converter_model,
)

ROOT = Path(__file__).resolve().parents[2]

#: Topologies this module can emit.
TOPOLOGIES = ("boost", "flyback")


def load_topology_config(topology: str,
                         path: str | Path | None = None) -> dict[str, Any]:
    """Load and check a converter config. Fails closed on any missing key."""
    if topology not in TOPOLOGIES:
        raise ConverterConfigError(f"unknown topology {topology!r}")
    source = Path(path) if path is not None else (
        ROOT / "config" / f"converter_{topology}.yaml")
    if not source.is_file():
        raise ConverterConfigError(f"{source} is missing")
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    if str(cfg.get("topology")) != topology:
        raise ConverterConfigError(
            f"{source} declares topology {cfg.get('topology')!r}, "
            f"expected {topology!r}")
    for key in ("conditions", "rectifier", "model_selection", "vendors"):
        if key not in cfg:
            raise ConverterConfigError(f"{source} is missing {key!r}")
    return cfg


def _check_positive(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ConverterConfigError(f"{name} must be positive, got {value!r}")
    return number


def _rectifier_model(spec: Mapping[str, Any]) -> str:
    return (".model DFW D(IS={isat:g} N={n:g} RS={rs:g} CJO={cjo:g})").format(
        isat=float(spec["saturation_current_a"]),
        n=float(spec["emission_coefficient"]),
        rs=float(spec["series_resistance_ohm"]),
        cjo=float(spec["junction_capacitance_f"]),
    )


def _deck(*lines: str) -> str:
    """A deck the solver can read: title line first, then the body."""
    return "\n".join(lines) + "\n"


def _drive(model: Mapping[str, Any], config: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Shared schedule: returns (period, edge, on_time, max_step)."""
    cond = config["conditions"]
    op = model["operating_point"]
    freq = _check_positive(op["f_sw_hz"], "f_sw_hz")
    duty = float(cond["duty"])
    if not 0.0 < duty < 1.0:
        raise ConverterConfigError(f"duty must be in (0,1), got {duty}")
    period = 1.0 / freq
    edge = _check_positive(op["edge_time_s"], "edge_time_s")
    on_time = duty * period - 2.0 * edge
    if on_time <= 0.0:
        raise ConverterConfigError(
            f"duty/edge leave no on-time ({on_time:g} s)")
    max_step = float(cond["simulation"]["max_step_fraction_of_period"]) * period
    return period, edge, on_time, max_step


def build_boost_netlist(model: Mapping[str, Any],
                        config: Mapping[str, Any]) -> tuple[str, dict]:
    """Emit the boost deck and the schedule record that describes it."""
    cond = config["conditions"]
    op = model["operating_point"]
    vgs = float(model["gate_drive_v"])
    vin = _check_positive(op["vbus_v"], "vbus_v")
    period, edge, on_time, max_step = _drive(model, config)
    t_end = int(cond["simulation"]["cycles"]) * period

    nodes = {"drain": "sw", "gate": "glu", "source": "0", "tj": "tj"}
    # A fourth Tj port is a real port: leaving it unbound aborts LTspice (VM-10).
    thermal = (f"Vtj tj 0 {float(op.get('temperature_c', 25.0)):g}"
               if "tj" in model["pin_roles"] else None)
    text = _deck(
        f"* BOOST {model['vendor']} {model['tier_key']}",
        f".include {model['library']}",
        f"Vbus vin 0 DC {vin:g}",
        f"Lout vin swl {_check_positive(op['l_h'], 'l_h'):g}",
        f"Rdcr swl sw {float(op['inductor_dcr_ohm']):g}",
        *([thermal] if thermal else []),
        _x_line("dut", model["subcircuit"], model["pin_roles"], nodes),
        f"Vg glu 0 PULSE(0 {vgs:g} 0 {edge:g} {edge:g} {on_time:g} {period:g})",
        # Rectifier: anode at the switch node, cathode at the output.
        "Dfw sw vout DFW",
        f"Cout vout_c 0 {_check_positive(op['c_out_f'], 'c_out_f'):g}",
        f"Resr vout vout_c {float(op['esr_ohm']):g}",
        f"Rload vout 0 {_check_positive(op['r_load_ohm'], 'r_load_ohm'):g}",
        _rectifier_model(config["rectifier"]),
        f".tran 0 {t_end:g} 0 {max_step:g}",
        ".end",
    )
    schedule = {"topology": "boost", "period_s": period, "t_end_s": t_end,
                "max_step_s": max_step, "on_time_s": on_time,
                "expected_vout_v": vin / (1.0 - float(cond["duty"]))}
    return text, schedule


def build_flyback_netlist(model: Mapping[str, Any],
                          config: Mapping[str, Any]) -> tuple[str, dict]:
    """Emit the flyback deck: coupled inductor, RCD clamp, secondary rectifier."""
    cond = config["conditions"]
    op = model["operating_point"]
    vgs = float(model["gate_drive_v"])
    vin = _check_positive(op["vbus_v"], "vbus_v")
    period, edge, on_time, max_step = _drive(model, config)
    lp = _check_positive(cond["l_primary_h"], "l_primary_h")
    ratio = _check_positive(cond["turns_ratio"], "turns_ratio")
    k = float(cond["coupling_k"])
    if not 0.0 < k < 1.0:
        raise ConverterConfigError(f"coupling_k must be in (0,1), got {k}")
    ls = lp * ratio * ratio
    clamp = cond["clamp"]
    t_end = int(cond["simulation"]["cycles"]) * period

    nodes = {"drain": "swp", "gate": "glu", "source": "0"}
    text = _deck(
        f"* FLYBACK {model['vendor']} {model['tier_key']}",
        f".include {model['library']}",
        f"Vbus vin 0 DC {vin:g}",
        # Primary vin -> swp, secondary 0 -> sec.  The windings are dot-
        # opposite in this convention, which is what makes a flyback a flyback:
        # while the switch is on, V(sec) is negative and the rectifier blocks;
        # when the switch opens, V(sec) rises and the stored energy transfers.
        # Wiring them same-end instead makes the rectifier conduct during the
        # on-time, the primary shorts the secondary, and Vout sits at zero --
        # measured before this was corrected.
        f"Lp vin swp {lp:g}",
        f"Ls 0 secw {ls:g}",
        f"K1 Lp Ls {k:g}",
        _x_line("dut", model["subcircuit"], model["pin_roles"], nodes),
        f"Vg glu 0 PULSE(0 {vgs:g} 0 {edge:g} {edge:g} {on_time:g} {period:g})",
        # RCD clamp across the primary: the leakage energy lands here, which is
        # why the coupling factor is declared below 1 rather than at 1.
        "Dcl swp clp DFW",
        f"Ccl clp vin {_check_positive(clamp['c_f'], 'clamp.c_f'):g}",
        f"Rcl clp vin {_check_positive(clamp['r_ohm'], 'clamp.r_ohm'):g}",
        # Secondary DCR in series with the winding, not across it: wiring it
        # as a shunt shorted the winding to ground and held Vout at 0 V.
        f"Rdcr secw sec {float(op['inductor_dcr_ohm']):g}",
        "Dsec sec vout DFW",
        f"Cout vout_c 0 {_check_positive(op['c_out_f'], 'c_out_f'):g}",
        f"Resr vout vout_c {float(op['esr_ohm']):g}",
        f"Rload vout 0 {_check_positive(op['r_load_ohm'], 'r_load_ohm'):g}",
        _rectifier_model(config["rectifier"]),
        f".tran 0 {t_end:g} 0 {max_step:g}",
        ".end",
    )
    schedule = {"topology": "flyback", "period_s": period, "t_end_s": t_end,
                "max_step_s": max_step, "on_time_s": on_time,
                "secondary_h": ls,
                "expected_vout_v": vin * ratio * float(cond["duty"])
                / (1.0 - float(cond["duty"]))}
    return text, schedule


def build_netlist(topology: str, model: Mapping[str, Any],
                  config: Mapping[str, Any]) -> tuple[str, dict]:
    if topology == "boost":
        return build_boost_netlist(model, config)
    if topology == "flyback":
        return build_flyback_netlist(model, config)
    raise ConverterConfigError(f"unknown topology {topology!r}")


def _time_weighted(t: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    tw, yw = t[mask], y[mask]
    if tw.size < 2:
        raise ConverterModelError("measurement window not reached")
    return float(np.sum(0.5 * (yw[1:] + yw[:-1]) * np.diff(tw))
                 / (tw[-1] - tw[0]))


def run_solver(topology: str, vendor: str, tier_key: str = "tier4",
               *, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run the bench on the compiled solver and report Vout / I_L / efficiency.

    A deck the solver's envelope does not accept is reported as ``N/A`` with the
    reason rather than approximated or silently skipped.
    """
    from engine.ir.parse import read_deck
    from engine.solver.transient import solve_transient

    cfg = config if config is not None else load_topology_config(topology)
    model = resolve_converter_model(cfg, vendor, tier_key)
    text, schedule = build_netlist(topology, model, cfg)
    probe = ROOT / "reports" / "models" / f"_bench_{topology}_{vendor}.cir"
    probe.write_text(text, encoding="ascii")
    try:
        circuit = read_deck(probe).circuit
        result = solve_transient(circuit, engine="compiled",
                                 end_time=schedule["t_end_s"],
                                 max_step=schedule["max_step_s"],
                                 adaptive=True)
    except Exception as exc:                      # noqa: BLE001
        return {"vendor": vendor, "topology": topology, "status": "n/a",
                "reason": f"{type(exc).__name__}: {exc}"[:240]}
    finally:
        probe.unlink(missing_ok=True)

    truncated = [w for w in result.warnings if "sample buffer full" in w]
    if truncated:
        return {"vendor": vendor, "topology": topology, "status": "n/a",
                "reason": f"run truncated: {truncated[0]}"}

    y = {k: np.asarray(v, dtype=float) for k, v in result.traces.items()}
    t = y["time"]
    settling = int(cfg["conditions"]["simulation"]["settling_cycles"])
    window = t >= settling * schedule["period_s"]
    vout = _time_weighted(t, y["V(vout)"], window)
    pin = _time_weighted(t, -y["V(vin)"] * y["I(Vbus)"], window)
    if pin <= 0.0:
        return {"vendor": vendor, "topology": topology, "status": "n/a",
                "reason": f"input power is non-positive ({pin:g} W)"}
    inductor = "I(Lout)" if "I(Lout)" in y else "I(Lp)"
    pout = vout * vout / float(cfg["conditions"]["r_load_ohm"])
    return {"vendor": vendor, "topology": topology, "status": "ok",
            "vout": vout,
            "il": _time_weighted(t, np.abs(y[inductor]), window),
            "pin": pin, "eff": 100.0 * pout / pin, "steps": result.steps,
            "expected_vout": schedule["expected_vout_v"]}


def run_golden(topology: str, vendor: str, tier_key: str = "tier4",
               *, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The same bench executed by LTspice, for the like-for-like comparison.

    Same deck, same operating point, same measurement window and the same
    time-weighted averages as :func:`run_solver`; only the engine differs.
    """
    from simulation.engine import SpiceEngine, TranDirective

    cfg = config if config is not None else load_topology_config(topology)
    model = resolve_converter_model(cfg, vendor, tier_key)
    text, schedule = build_netlist(topology, model, cfg)
    body = "\n".join(line for line in text.splitlines()
                     if not line.lower().startswith(".tran"))
    engine = SpiceEngine()
    result = engine.run_transient(
        body,
        TranDirective(step_time=schedule["max_step_s"],
                      end_time=schedule["t_end_s"],
                      max_step=schedule["max_step_s"]))
    t = np.asarray(result.get("time"), dtype=float)
    vout_series = np.asarray(result.get("V(vout)"), dtype=float)
    ibus = np.asarray(result.get("I(Vbus)"), dtype=float)
    settling = int(cfg["conditions"]["simulation"]["settling_cycles"])
    window = t >= settling * schedule["period_s"]
    vout = _time_weighted(t, vout_series, window)
    vin = float(cfg["conditions"]["vbus_v"])
    pin = _time_weighted(t, -vin * ibus, window)
    pout = vout * vout / float(cfg["conditions"]["r_load_ohm"])
    inductor = "I(Lout)" if "I(Lout)" in result.traces else "I(Lp)"
    return {"vendor": vendor, "topology": topology, "status": "ok",
            "vout": vout, "pin": pin,
            "il": _time_weighted(t, np.abs(np.asarray(result.get(inductor),
                                                      dtype=float)), window),
            "eff": 100.0 * pout / pin if pin > 0.0 else float("nan"),
            "engine": "ltspice"}
