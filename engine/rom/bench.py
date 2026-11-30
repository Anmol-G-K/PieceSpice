"""Solver-side benches: the same double-pulse topology, built as a circuit.

``simulation/testbenches/double_pulse.py`` builds the DPT as netlist *text* for
LTspice.  This module builds the same topology as an
:class:`engine.ir.circuit.Circuit`, so the two engines can be fed decks that
differ only in which model is instantiated -- the condition for model error to
cancel in a comparison.

The bench is deliberately explicit about the two things that decide whether a
comparison is fair: the device current is ``I(Lload) - I(Dclamp)`` on both
arms, and the clamp diode is a piecewise-linear element here rather than
LTspice's exponential one.  That second difference is a *solvability* cost of
the PWL form, and it is why the harness measures it instead of hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.ir.circuit import (
    AnalysisDirective,
    Circuit,
    DeviceModel,
    Element,
    ElementKind,
    NodeIndex,
    Waveform,
)
from engine.rom.spec import SolverRom


@dataclass(frozen=True, slots=True)
class DptConditions:
    """Operating point of the clamped-inductive double pulse."""

    vbus: float = 11.0
    vgs_on: float = 5.0
    i_load_target: float = 10.0
    l_load: float = 5.5e-6
    t1_on: float = 1.0e-6
    t1_width: float = 5.0e-6
    t2_on: float = 10.0e-6
    t2_width: float = 2.0e-6
    edge_time: float = 20e-9
    t_end: float = 14e-6
    max_step: float = 2e-9
    temperature_c: float = 25.0
    clamp_isat: float = 1e-12
    clamp_n: float = 1.0
    clamp_rs: float = 1e-3

    @classmethod
    def from_config(cls, config: dict) -> DptConditions:
        dpt = config.get("dpt", config)
        return cls(
            vbus=float(dpt["vbus"]),
            vgs_on=float(dpt["vgs_on"]),
            i_load_target=float(dpt.get("i_load_target", 10.0)),
            l_load=float(dpt["l_load"]),
            t1_on=float(dpt["t1_on"]),
            t1_width=float(dpt["t1_width"]),
            t2_on=float(dpt["t2_on"]),
            t2_width=float(dpt["t2_width"]),
            edge_time=float(dpt["edge_time"]),
            t_end=float(dpt["t_end"]),
            max_step=float(dpt["max_step"]),
            temperature_c=float(config.get("conditions", {})
                                .get("temperature", 25.0)),
        )

    def gate_waveform(self) -> Waveform:
        """Two pulses, same breakpoints as ``double_pulse._gate_pwl``."""
        edge = self.edge_time
        # The waveform must span the whole run even when a caller shortens
        # t_end for a quick check; otherwise the breakpoints are not monotone.
        stop = max(self.t_end, self.t2_on + self.t2_width + 2 * edge)
        points = [
            (0.0, 0.0),
            (self.t1_on - edge, 0.0),
            (self.t1_on, self.vgs_on),
            (self.t1_on + self.t1_width - edge, self.vgs_on),
            (self.t1_on + self.t1_width, 0.0),
            (self.t2_on - edge, 0.0),
            (self.t2_on, self.vgs_on),
            (self.t2_on + self.t2_width - edge, self.vgs_on),
            (self.t2_on + self.t2_width, 0.0),
            (stop, 0.0),
        ]
        return Waveform.pwl(points)


def instantiate(rom: SolverRom, ref: str,
                connections: dict[str, str]) -> tuple[Element, ...]:
    """Rename a ROM's elements for one instance in a bench.

    Pin nodes are mapped through *connections* (``d``/``g``/``s``); internal
    nodes are prefixed with the instance reference, exactly as the deck reader
    does for an ``X`` instance, so a trace named ``V(dut.gi)`` means the same
    thing on both arms.
    """
    prefix = f"{ref}."
    # A device port beyond d/g/s (the thermal ``tj`` port) is bound to the node
    # the bench drives. Without this the instantiation raises on the first
    # element that touches it, which is how a whole library became unmeasurable.
    mapping = {"d": connections["d"], "g": connections["g"],
               "s": connections["s"],
               "tj": connections.get("tj", f"{prefix}tj"),
               "di": f"{prefix}di", "gi": f"{prefix}gi", "ss": f"{prefix}ss"}
    for node in {n for e in rom.to_circuit().elements for n in e.nodes}:
        mapping.setdefault(node, f"{prefix}{node}")
    return tuple(
        Element(name=f"{prefix}{e.name}", kind=e.kind,
                nodes=tuple(mapping[n] for n in e.nodes),
                value=e.value, waveform=e.waveform, model=e.model,
                expression=e.expression, data=e.data)
        for e in rom.to_circuit().elements
    )


def dpt(rom: SolverRom, conditions: DptConditions | None = None, *,
        ref: str = "dut") -> Circuit:
    """The clamped-inductive double pulse with *rom* as the device under test."""
    cond = conditions or DptConditions()
    rom_circuit = rom.to_circuit()
    device = instantiate(rom, ref, {"d": "drain", "g": "gate", "s": "0",
                                    "tj": "tj"})
    thermal = ()
    if any("tj" in element.nodes for element in device):
        # The port is in volts = degC, matching the vendor testbench convention.
        thermal = (
            Element(name="Vtj", kind=ElementKind.VSOURCE, nodes=("tj", "0"),
                    waveform=Waveform.constant(cond.temperature_c)),
        )
    elements = (
        Element(name="Vbus", kind=ElementKind.VSOURCE, nodes=("vbus", "0"),
                waveform=Waveform.constant(cond.vbus)),
        Element(name="Lload", kind=ElementKind.INDUCTOR,
                nodes=("vbus", "drain"), value=cond.l_load),
        Element(name="Dclamp", kind=ElementKind.DIODE,
                nodes=("drain", "vbus"), model="DCLAMP"),
        Element(name="Vgs", kind=ElementKind.VSOURCE, nodes=("gate", "0"),
                waveform=cond.gate_waveform()),
    ) + thermal + device
    nodes: list[str] = []
    for element in elements:
        nodes.extend(element.nodes)
    directive = AnalysisDirective(kind="tran", raw=".tran (bench)",
                                  end_time=cond.t_end, start_time=0.0,
                                  max_step=cond.max_step)
    models = dict(rom_circuit.models)
    models["DCLAMP"] = DeviceModel(
        name="DCLAMP", family="D",
        params={"IS": str(cond.clamp_isat), "N": str(cond.clamp_n),
                "RS": str(cond.clamp_rs)})
    return Circuit(
        title=f"DPT {rom.device}",
        elements=elements,
        models=models,
        node_index=NodeIndex.build(nodes),
        directives=(directive,),
        temperature_c=cond.temperature_c,
    )


# ---------------------------------------------------------------------------
# Converter benches
# ---------------------------------------------------------------------------
#
# The DPT bench builds its circuit from the ROM's tables, never from the
# emitted ``.lib`` text. The converter benches are the same idea: the emitted
# ANN library states its channel as a ``G ... VALUE={}`` expression, which the
# engine refuses by contract, so a deck-text route cannot measure it. Here the
# device is instantiated from the ROM exactly as ``dpt`` does, and the rest of
# the converter is ordinary elements.


@dataclass
class BuckConditions:
    """Buck operating point, mirroring ``config/converter.yaml``."""

    vbus: float = 12.0
    vgs_on: float = 5.0
    duty: float = 0.45
    f_sw: float = 200e3
    l_h: float = 10e-6
    c_out_f: float = 22e-6
    r_load: float = 5.0
    edge_time: float = 20e-9
    cycles: int = 20
    settling_cycles: int = 5
    temperature_c: float = 25.0
    diode_isat: float = 1e-9
    diode_n: float = 1.0
    diode_rs: float = 0.02
    diode_cjo: float = 200e-12
    dcr_ohm: float = 0.006
    esr_ohm: float = 0.004
    max_step_fraction: float = 1.0 / 200.0


@dataclass
class BoostConditions:
    """Boost operating point, mirroring ``config/converter_boost.yaml``."""

    vbus: float = 12.0
    vgs_on: float = 5.0
    duty: float = 0.52
    f_sw: float = 200e3
    l_h: float = 22e-6
    c_out_f: float = 22e-6
    r_load: float = 12.0
    edge_time: float = 20e-9
    cycles: int = 20
    settling_cycles: int = 5
    temperature_c: float = 25.0
    diode_isat: float = 1e-9
    diode_n: float = 1.0
    diode_rs: float = 0.02
    diode_cjo: float = 200e-12
    dcr_ohm: float = 0.006
    esr_ohm: float = 0.004
    max_step_fraction: float = 1.0 / 200.0


def _gate_pulse(cond, period: float) -> Waveform:
    on = cond.duty * period
    return Waveform.pulse_wave(v1=0.0, v2=cond.vgs_on, td=0.0,
                               tr=cond.edge_time, tf=cond.edge_time,
                               pw=on, period=period)


def _converter_circuit(rom: SolverRom, cond, elements, directive, models,
                       ref: str = "dut", *,
                       connections: dict[str, str] | None = None) -> Circuit:
    # A buck switch sits between vin and the switch node; a boost switch sits
    # between the switch node and ground. Getting this mapping wrong still
    # solves -- it just solves a different circuit, at 0 V out.
    device = instantiate(rom, ref, {"tj": "tj",
                                    **(connections or {"d": "sw", "g": "gate",
                                                       "s": "0"})})
    extra = ()
    if any("tj" in element.nodes for element in device):
        extra = (Element(name="Vtj", kind=ElementKind.VSOURCE,
                         nodes=("tj", "0"),
                         waveform=Waveform.constant(cond.temperature_c)),)
    body = tuple(elements) + extra + device
    nodes: list[str] = []
    for element in body:
        nodes.extend(element.nodes)
    # The ROM brings its own models (the body diode names one); keep them.
    all_models = dict(rom.to_circuit().models)
    all_models.update(models)
    return Circuit(
        title=f"{type(cond).__name__} {rom.device}",
        elements=body,
        models=all_models,
        node_index=NodeIndex.build(nodes),
        directives=(directive,),
        temperature_c=cond.temperature_c,
    )


def buck(rom: SolverRom, conditions: BuckConditions | None = None, *,
         ref: str = "dut") -> Circuit:
    """Synchronous-free buck: high-side ROM switch plus a freewheel diode."""
    cond = conditions or BuckConditions()
    period = 1.0 / cond.f_sw
    elements = (
        Element(name="Vbus", kind=ElementKind.VSOURCE, nodes=("bus", "0"),
                waveform=Waveform.constant(cond.vbus)),
        Element(name="Vhssense", kind=ElementKind.VSOURCE,
                nodes=("bus", "vin"), waveform=Waveform.constant(0.0)),
        # High-side switch: the gate is driven relative to its own source.
        Element(name="Vgs", kind=ElementKind.VSOURCE, nodes=("gate", "sw"),
                waveform=_gate_pulse(cond, period)),
        Element(name="Lout", kind=ElementKind.INDUCTOR,
                nodes=("sw", "lx"), value=cond.l_h),
        Element(name="Rdcr", kind=ElementKind.RESISTOR,
                nodes=("lx", "vout"), value=cond.dcr_ohm),
        Element(name="Cout", kind=ElementKind.CAPACITOR,
                nodes=("vout_c", "0"), value=cond.c_out_f),
        Element(name="Resr", kind=ElementKind.RESISTOR,
                nodes=("vout", "vout_c"), value=cond.esr_ohm),
        Element(name="Rload", kind=ElementKind.RESISTOR,
                nodes=("vout", "0"), value=cond.r_load),
    )
    directive = AnalysisDirective(
        kind="tran", raw=".tran (buck)", end_time=cond.cycles * period,
        start_time=0.0, max_step=cond.max_step_fraction * period)
    models = {"DFW": DeviceModel(
        name="DFW", family="D",
        params={"IS": str(cond.diode_isat), "N": str(cond.diode_n),
                "RS": str(cond.diode_rs), "CJO": str(cond.diode_cjo)})}
    circuit = _converter_circuit(
        rom, cond, elements, directive, models, ref,
        connections={"d": "vin", "g": "gate", "s": "sw"})
    # The freewheel diode returns to the low side: 0 -> sw.
    freewheel = Element(name="Dfw", kind=ElementKind.DIODE,
                        nodes=("0", "sw"), model="DFW")
    body = tuple(circuit.elements) + (freewheel,)
    nodes = [node for element in body for node in element.nodes]
    return Circuit(title=circuit.title, elements=body, models=circuit.models,
                   node_index=NodeIndex.build(nodes),
                   directives=circuit.directives,
                   temperature_c=cond.temperature_c)


def boost(rom: SolverRom, conditions: BoostConditions | None = None, *,
          ref: str = "dut") -> Circuit:
    """Boost: the ROM switch pulls the inductor node low, diode to the output."""
    cond = conditions or BoostConditions()
    period = 1.0 / cond.f_sw
    elements = (
        Element(name="Vbus", kind=ElementKind.VSOURCE, nodes=("bus", "0"),
                waveform=Waveform.constant(cond.vbus)),
        Element(name="Lout", kind=ElementKind.INDUCTOR,
                nodes=("bus", "swl"), value=cond.l_h),
        Element(name="Rdcr", kind=ElementKind.RESISTOR,
                nodes=("swl", "sw"), value=cond.dcr_ohm),
        Element(name="Vgs", kind=ElementKind.VSOURCE, nodes=("gate", "0"),
                waveform=_gate_pulse(cond, period)),
        Element(name="Cout", kind=ElementKind.CAPACITOR,
                nodes=("vout_c", "0"), value=cond.c_out_f),
        Element(name="Resr", kind=ElementKind.RESISTOR,
                nodes=("vout", "vout_c"), value=cond.esr_ohm),
        Element(name="Rload", kind=ElementKind.RESISTOR,
                nodes=("vout", "0"), value=cond.r_load),
    )
    directive = AnalysisDirective(
        kind="tran", raw=".tran (boost)", end_time=cond.cycles * period,
        start_time=0.0, max_step=cond.max_step_fraction * period)
    models = {"DFW": DeviceModel(
        name="DFW", family="D",
        params={"IS": str(cond.diode_isat), "N": str(cond.diode_n),
                "RS": str(cond.diode_rs), "CJO": str(cond.diode_cjo)})}
    circuit = _converter_circuit(rom, cond, elements, directive, models, ref)
    output = Element(name="Dout", kind=ElementKind.DIODE,
                     nodes=("sw", "vout"), model="DFW")
    body = tuple(circuit.elements) + (output,)
    nodes = [node for element in body for node in element.nodes]
    return Circuit(title=circuit.title, elements=body, models=circuit.models,
                   node_index=NodeIndex.build(nodes),
                   directives=circuit.directives,
                   temperature_c=cond.temperature_c)
