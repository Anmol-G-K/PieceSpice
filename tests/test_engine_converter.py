"""The converter benches: the engine arm builds the deck's circuit.

Buck and boost could not be measured until the engine had a converter bench of
its own. The emitted ANN library states its channel as a ``G ... VALUE={}``
expression, which the engine refuses by contract, so the arm has to be built
from the ROM's tables the way the DPT bench always was.

These tests pin the properties that made the first version wrong: the switch
mapping (a buck switch sits between ``vin`` and ``sw``, a boost switch between
``sw`` and ground), the parasitics that make both arms solve the same circuit,
the simulated duration, and the thermal port.
"""

from __future__ import annotations

import os

import pytest

from engine.ir.circuit import Circuit, Element, ElementKind, NodeIndex
from engine.rom.bench import (BoostConditions, BuckConditions, boost, buck)
from engine.rom.bench import _gate_pulse

LIVE = os.environ.get("PIECESPICE_LIVE", "1") not in ("0", "false", "False")


class _StubRom:
    """A ROM whose elements name every node a converter needs."""

    device = "STUB"

    def __init__(self, thermal: bool = False) -> None:
        self.thermal = thermal

    def to_circuit(self) -> Circuit:
        elements = [
            Element(name="RDS", kind=ElementKind.RESISTOR, nodes=("d", "s"),
                    value=1.0),
        ]
        if self.thermal:
            elements.append(Element(name="RTJ", kind=ElementKind.RESISTOR,
                                    nodes=("tj", "s"), value=1e6))
        nodes = [n for element in elements for n in element.nodes]
        return Circuit(title="stub", elements=elements, models={},
                       node_index=NodeIndex.build(nodes), directives=(),
                       temperature_c=25.0)


def _names(circuit: Circuit) -> set[str]:
    return {element.name for element in circuit.elements}


def _element(circuit: Circuit, name: str) -> Element:
    return next(element for element in circuit.elements if element.name == name)


# ---------------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------------

def test_buck_carries_the_deck_topology():
    circuit = buck(_StubRom())
    names = _names(circuit)
    for required in ("Vbus", "Vhssense", "Vgs", "Lout", "Rdcr", "Cout",
                     "Resr", "Rload", "Dfw"):
        assert required in names, f"{required} missing from the buck bench"


def test_boost_carries_the_deck_topology():
    names = _names(boost(_StubRom()))
    for required in ("Vbus", "Lout", "Rdcr", "Vgs", "Cout", "Resr", "Rload",
                     "Dout"):
        assert required in names, f"{required} missing from the boost bench"


def test_the_buck_switch_sits_between_vin_and_the_switch_node():
    """``drain=sw, source=0`` is the *boost* mapping.

    With it, the buck solved cleanly and delivered 0.0003 V instead of 5.3 V --
    a ratio computed against a non-run. The drain must reach ``vin``.
    """
    device = [element for element in buck(_StubRom()).elements
              if element.name.startswith("dut.")]
    assert device, "the ROM was not instantiated"
    assert any("vin" in element.nodes for element in device),         "the buck drain must reach vin, not ground"


def test_the_boost_switch_pulls_the_inductor_node_low():
    device = [element for element in boost(_StubRom()).elements
              if element.name.startswith("dut.")]
    assert any("sw" in element.nodes for element in device)
    assert not any("vin" in element.nodes for element in device),         "the boost switch must not reach vin directly"


def test_buck_freewheel_diode_returns_to_the_low_side():
    diode = _element(buck(_StubRom()), "Dfw")
    assert diode.kind is ElementKind.DIODE
    assert diode.nodes == ("0", "sw")


def test_boost_rectifier_points_from_switch_node_to_output():
    diode = _element(boost(_StubRom()), "Dout")
    assert diode.nodes == ("sw", "vout")


# ---------------------------------------------------------------------------
# Parity with the emitted deck
# ---------------------------------------------------------------------------

def test_parasitics_are_on_the_bench():
    """Without DCR and ESR the engine solved a lighter circuit than the deck."""
    buck_circuit = buck(_StubRom())
    assert _element(buck_circuit, "Rdcr").value == pytest.approx(0.006)
    assert _element(buck_circuit, "Resr").value == pytest.approx(0.004)
    assert _element(buck_circuit, "Lout").nodes == ("sw", "lx")
    assert _element(buck_circuit, "Cout").nodes == ("vout_c", "0")

    boost_circuit = boost(_StubRom())
    assert _element(boost_circuit, "Rdcr").nodes == ("swl", "sw")


def test_duration_and_step_come_from_the_conditions():
    cond = BuckConditions(f_sw=200e3, cycles=300, max_step_fraction=0.01)
    directive = buck(_StubRom(), cond).directives[0]
    period = 1.0 / cond.f_sw
    assert directive.end_time == pytest.approx(300 * period)
    assert directive.max_step == pytest.approx(0.01 * period)


def test_the_gate_pulse_matches_the_duty():
    cond = BuckConditions(f_sw=200e3, duty=0.4, vgs_on=5.0)
    waveform = _gate_pulse(cond, 1.0 / cond.f_sw)
    assert waveform.pulse[0] == 0.0
    assert waveform.pulse[1] == pytest.approx(5.0)
    assert waveform.pulse[5] == pytest.approx(0.4 / cond.f_sw)


# ---------------------------------------------------------------------------
# The thermal port
# ---------------------------------------------------------------------------

def test_a_thermal_rom_gets_its_port_driven():
    circuit = buck(_StubRom(thermal=True))
    sources = [element for element in circuit.elements
               if element.kind is ElementKind.VSOURCE
               and element.nodes == ("tj", "0")]
    assert sources, "a floating thermal port aborts the bench"


def test_a_three_pin_rom_gets_no_thermal_source():
    assert not [element for element in buck(_StubRom()).elements
                if "tj" in element.nodes]


# ---------------------------------------------------------------------------
# A real solve (live: building a ROM needs the capacitance sweep)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not LIVE, reason="building a solver ROM needs live LTspice")
def test_a_real_buck_reaches_its_operating_point():
    from engine.rom import solver_rom
    from engine.solver.transient import solve_transient

    rom = solver_rom("epc2216", basis="t4ann")
    cond = BuckConditions(cycles=300, max_step_fraction=0.01, l_h=22e-6,
                          c_out_f=47e-6, r_load=5.0)
    result = solve_transient(buck(rom, cond), engine="compiled")
    vout = float(result.voltage("vout")[-1])
    # The deck measures 5.31 V; a converter that is not switching reads ~0 V.
    assert 4.5 < vout < 6.2, f"buck vout {vout:.3f} V is not a converter"


@pytest.mark.skipif(not LIVE, reason="building a solver ROM needs live LTspice")
def test_a_real_boost_steps_up():
    from engine.rom import solver_rom
    from engine.solver.transient import solve_transient

    rom = solver_rom("epc2216", basis="t4ann")
    cond = BoostConditions(cycles=300, max_step_fraction=0.01)
    result = solve_transient(boost(rom, cond), engine="compiled")
    vout = float(result.voltage("vout")[-1])
    assert 21.0 < vout < 27.0, f"boost vout {vout:.3f} V is not a boost"
