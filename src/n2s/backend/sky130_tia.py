"""Experimental SKY130 transistor-level transimpedance amplifier deck."""
from __future__ import annotations

import math
from pathlib import Path

from n2s.backend.sky130_analog import (
    _SUPPORTED_CORNERS,
    _resolve_sky130_spice_library,
    sky130_res_high_po_geometry,
)
from n2s.backend.spice import _number


def generate_sky130_tia(
    *,
    pdk_root: str | Path,
    corner: str = "tt",
    vdd: float = 1.8,
    input_common_mode: float = 0.9,
    bias_resistance_ohm: float = 100_000.0,
    feedback_resistance_ohm: float = 100_000.0,
    feedback_capacitance_f: float = 100e-15,
    input_current_peak_a: float = 100e-9,
    input_frequency_hz: float = 10e3,
    transistor_length_um: float = 0.5,
    input_width_um: float = 2.0,
    load_width_um: float = 2.0,
    tail_width_um: float = 1.0,
    load_capacitance_f: float = 2e-12,
) -> tuple[str, dict[str, object]]:
    """Render a closed-loop TIA around the SKY130 differential OTA core.

    The non-inverting input is held at input_common_mode. The input current is
    injected into the inverting summing node; Rf and Cf provide parallel
    negative feedback. MOS and resistor devices use the SKY130 PDK. This is
    an experimental first-pass topology, not a compensated/signoff design.
    """
    values = {
        "vdd": vdd,
        "input_common_mode": input_common_mode,
        "bias_resistance_ohm": bias_resistance_ohm,
        "feedback_resistance_ohm": feedback_resistance_ohm,
        "feedback_capacitance_f": feedback_capacitance_f,
        "input_current_peak_a": input_current_peak_a,
        "input_frequency_hz": input_frequency_hz,
        "transistor_length_um": transistor_length_um,
        "input_width_um": input_width_um,
        "load_width_um": load_width_um,
        "tail_width_um": tail_width_um,
        "load_capacitance_f": load_capacitance_f,
    }
    for name, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if corner not in _SUPPORTED_CORNERS:
        raise ValueError(f"corner must be one of {sorted(_SUPPORTED_CORNERS)}.")
    if not 0 < vdd <= 1.95:
        raise ValueError("vdd must be in the SKY130 1.8 V MOS model range (0, 1.95] V.")
    if not 0 < input_common_mode < vdd:
        raise ValueError("input_common_mode must be between ground and vdd.")
    if not 0 < bias_resistance_ohm:
        raise ValueError("bias_resistance_ohm must be positive.")
    if feedback_resistance_ohm <= 0:
        raise ValueError("feedback_resistance_ohm must be positive.")
    if feedback_capacitance_f < 0 or load_capacitance_f < 0:
        raise ValueError("Feedback and load capacitances must be non-negative.")
    if input_current_peak_a <= 0 or input_current_peak_a > 1e-3:
        raise ValueError("input_current_peak_a must be in (0, 1 mA].")
    if input_frequency_hz <= 0:
        raise ValueError("input_frequency_hz must be positive.")
    if min(transistor_length_um, input_width_um, load_width_um, tail_width_um) <= 0:
        raise ValueError("All transistor dimensions must be positive.")

    _pdk_dir, library_path = _resolve_sky130_spice_library(pdk_root)
    bias_geometry = sky130_res_high_po_geometry(bias_resistance_ohm)
    length = _number(transistor_length_um) + "u"
    win = _number(input_width_um) + "u"
    wload = _number(load_width_um) + "u"
    wtail = _number(tail_width_um) + "u"

    lines = [
        "* Neural2Silicon experimental SKY130 closed-loop TIA.",
        "* Six-MOS differential OTA + PDK resistor-fed NMOS tail-current mirror.",
        "* Input current enters the inverting summing node; Rf || Cf closes feedback.",
        "* Stability and performance are uncharacterized until real-PDK simulation.",
        f'.lib "{library_path}" {corner}',
        ".option numdgt=12",
        ".temp 27",
        f"VDD vdd 0 DC {_number(vdd)}",
        f"VREF inp 0 DC {_number(input_common_mode)}",
        f"IIN 0 inm DC 0 AC 1 SIN(0 {_number(input_current_peak_a)} {_number(input_frequency_hz)})",
        "",
        "* PDK resistor and diode-connected NMOS establish the tail-current reference.",
        f"X_BIAS_RES vdd vbias 0 sky130_fd_pr__res_high_po w={_number(bias_geometry['width_um'])}u l={_number(bias_geometry['length_um'])}u",
        f"X_NBIAS vbias vbias 0 0 sky130_fd_pr__nfet_01v8 l={length} w={wtail}",
        "",
        "* PMOS current-mirror active load and NMOS differential input pair.",
        f"X_PLOAD_REF nref nref vdd vdd sky130_fd_pr__pfet_01v8 l={length} w={wload}",
        f"X_PLOAD_OUT out nref vdd vdd sky130_fd_pr__pfet_01v8 l={length} w={wload}",
        f"X_NINP nref inp tail 0 sky130_fd_pr__nfet_01v8 l={length} w={win}",
        f"X_NINM out inm tail 0 sky130_fd_pr__nfet_01v8 l={length} w={win}",
        f"X_NTAIL tail vbias 0 0 sky130_fd_pr__nfet_01v8 l={length} w={wtail}",
        "",
        "* Closed-loop transimpedance feedback network.",
        f"R_FEEDBACK out inm {_number(feedback_resistance_ohm)}",
        f"C_FEEDBACK out inm {_number(feedback_capacitance_f)}",
        f"C_LOAD out 0 {_number(load_capacitance_f)}",
        "",
        ".control",
        "set noaskquit",
        "set wr_singlescale",
        "op",
        "print v(out)",
        "print v(inm)",
        "print v(nref)",
        "print v(tail)",
        "ac dec 40 1 100Meg",
        "* AC input current is 1 A, so v(out) is the complex transimpedance in ohms.",
        "let transimpedance_real = real(v(out))",
        "let transimpedance_imag = imag(v(out))",
        "wrdata tia_ac.dat frequency transimpedance_real transimpedance_imag",
        "tran 1n 100u",
        "wrdata tia_tran.dat time v(inp) v(inm) v(out)",
        "quit",
        ".endc",
        ".end",
    ]
    deck = "\n".join(lines) + "\n"
    report: dict[str, object] = {
        "schema": "n2s.sky130-tia/v1",
        "backend": "sky130_closed_loop_tia",
        "corner": corner,
        "model_library": str(library_path),
        "topology": "six-MOS differential OTA with resistor-fed NMOS mirror and parallel Rf/Cf feedback",
        "transistor_count": 6,
        "resistor_count": 2,
        "capacitor_count": 2,
        "biasing": {
            "implementation": "pdk_pplus_poly_resistor_and_diode_connected_nmos_current_mirror",
            "bias_resistance_ohm": float(bias_resistance_ohm),
            "bias_resistor_geometry": bias_geometry,
        },
        "feedback": {
            "resistance_ohm": float(feedback_resistance_ohm),
            "capacitance_f": float(feedback_capacitance_f),
            "ideal_feedback_corner_hz": (
                1.0 / (2.0 * math.pi * feedback_resistance_ohm * feedback_capacitance_f)
                if feedback_capacitance_f > 0 else None
            ),
        },
        "input": {
            "common_mode_v": float(input_common_mode),
            "current_peak_a": float(input_current_peak_a),
            "frequency_hz": float(input_frequency_hz),
            "ac_current_a": 1.0,
            "ac_excitation": "1 A small-signal current; complex output voltage is transimpedance in ohms",
        },
        "supply_v": float(vdd),
        "analyses": ["operating_point", "ac", "transient"],
        "simulation_performed": False,
        "limitations": [
            "first-pass single-stage OTA and feedback compensation; loop stability is not established",
            "bias mirror is a simple 1:1 reference; mismatch, startup and PVT behavior require characterization",
            "no measured gain, bandwidth, phase margin, noise, mismatch or silicon validation",
            "default transistor sizing is experimental and not a qualified design",
        ],
    }
    return deck, report
