"""The thermal ``tj`` port: a real port, bound the same way in both engines.

CPM2-1200's Tier-3 library declares a fourth ``tj`` port (volts = degC). Three
places had to learn about it, and each failed in a way that made the library
unmeasurable rather than wrong:

- the harness's pin table raised ``unexpected pin 'tj'``;
- the solver's instantiation raised ``KeyError`` on the first element touching it;
- the bench never drove it, leaving the port floating.

These tests pin the contract: the header is read, the port is bound, the bench
drives it, and an unknown port still fails loudly.
"""

from __future__ import annotations

import pytest

from engine.harness.comparison import _rom_subcircuit
from engine.ir.circuit import AnalysisDirective, Circuit, Element, ElementKind
from engine.ir.circuit import NodeIndex, Waveform
from engine.rom.bench import dpt, instantiate


def _library(tmp_path, header: str):
    path = tmp_path / "device.lib"
    path.write_text(
        "thermal test lib\n" + header + "\n"
        "R1 d x 1\nR2 x s 1\nR3 g s 1G\n.ends\n",
        encoding="ascii")
    return path


def test_header_with_thermal_port_resolves_the_role(tmp_path):
    lib = _library(tmp_path, ".subckt ROM d g s tj")
    name, roles = _rom_subcircuit(lib)
    assert name == "ROM"
    assert roles == ["drain", "gate", "source", "tj"]


def test_header_without_thermal_port_is_unchanged(tmp_path):
    lib = _library(tmp_path, ".subckt ROM d g s")
    assert _rom_subcircuit(lib)[1] == ["drain", "gate", "source"]


def test_an_unknown_port_still_fails_loudly(tmp_path):
    """Accepting ``tj`` must not turn the pin table into "anything goes"."""
    lib = _library(tmp_path, ".subckt ROM d g s kelvin")
    with pytest.raises(ValueError, match="unexpected pin"):
        _rom_subcircuit(lib)


class _ThermalRom:
    """The smallest ROM that touches the thermal node."""

    device = "STUB"

    def to_circuit(self) -> Circuit:
        elements = (
            Element(name="RDS", kind=ElementKind.RESISTOR, nodes=("d", "s"),
                    value=1.0),
            Element(name="RTJ", kind=ElementKind.RESISTOR, nodes=("tj", "s"),
                    value=1e6),
        )
        nodes = [n for element in elements for n in element.nodes]
        return Circuit(
            title="thermal stub", elements=elements, models={},
            node_index=NodeIndex.build(nodes), directives=(),
            temperature_c=25.0)


def test_instantiate_binds_the_thermal_port_to_the_bench_node():
    elements = instantiate(_ThermalRom(), "dut",
                           {"d": "drain", "g": "gate", "s": "0", "tj": "tj"})
    thermal = [e for e in elements if "tj" in e.nodes]
    assert thermal, "the thermal element survived instantiation"
    assert all("dut.tj" not in e.nodes for e in thermal)


def test_instantiate_does_not_need_a_thermal_connection():
    """A three-pin caller still works; the port is given a private node."""
    elements = instantiate(_ThermalRom(), "dut",
                           {"d": "drain", "g": "gate", "s": "0"})
    assert any("dut.tj" in e.nodes for e in elements)


def test_dpt_drives_the_thermal_port_with_a_source():
    circuit = dpt(_ThermalRom())
    sources = [e for e in circuit.elements
               if e.kind == ElementKind.VSOURCE and "tj" in e.nodes]
    assert sources, "a floating thermal port aborts LTspice; it must be driven"
    assert sources[0].nodes == ("tj", "0")


def test_dpt_leaves_a_three_pin_rom_alone():
    """No thermal element, no extra source -- the deck stays what it was."""

    class _Plain(_ThermalRom):
        def to_circuit(self) -> Circuit:
            elements = (
                Element(name="RDS", kind=ElementKind.RESISTOR,
                        nodes=("d", "s"), value=1.0),
            )
            nodes = [n for element in elements for n in element.nodes]
            return Circuit(
                title="plain stub", elements=elements, models={},
                node_index=NodeIndex.build(nodes), directives=(),
                temperature_c=25.0)

    circuit = dpt(_Plain())
    assert not [e for e in circuit.elements if "tj" in e.nodes]


def test_the_thermal_source_matches_the_configured_temperature():
    from engine.rom.bench import DptConditions

    circuit = dpt(_ThermalRom(), DptConditions(temperature_c=125.0))
    source = next(e for e in circuit.elements if "tj" in e.nodes)
    assert isinstance(source.waveform, Waveform)
    assert "125" in repr(source.waveform)


def test_analysis_directive_is_still_present():
    assert any(isinstance(d, AnalysisDirective) for d in dpt(_ThermalRom()).directives)
