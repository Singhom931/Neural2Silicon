"""Experimental SKY130 OTA characterization deck with a transistor-level bias mirror.

The amplifier core uses six foundry 1.8 V MOS devices and one PDK resistor. The bias reference
is a simple resistor-fed NMOS mirror; this is not yet a closed-loop TIA or
a signoff-ready analog cell.
"""
from __future__ import annotations

import math
from pathlib import Path

from n2s.backend.sky130_analog import (
    _SUPPORTED_CORNERS,
    _resolve_sky130_spice_library,
    sky130_res_high_po_geometry,
)
from n2s.backend.spice import _number


def generate_sky130_ota(
    *,
    pdk_root: str | Path,
    corner: str = "tt",
    vdd: float = 1.8,
    input_common_mode: float = 0.9,
    bias_resistance_ohm: float = 100_000.0,
    input_differential: float = 1e-3,
    transistor_length_um: float = 0.5,
    input_width_um: float = 2.0,
    load_width_um: float = 2.0,
    tail_width_um: float = 1.0,
    load_capacitance_f: float = 2e-12,
) -> tuple[str, dict[str, object]]:
    """Render a six-MOS OTA bench with a PDK-backed bias-current mirror.

    The circuit is a classic NMOS differential pair, PMOS current-mirror load,
    and NMOS tail-current sink. A PDK P+ poly resistor and diode-connected
    NMOS establish a mirrored tail current without an ideal bias source. The bench performs
    operating-point, AC and transient analyses when run by ngspice.
    """
    values = {
        "vdd": vdd,
        "input_common_mode": input_common_mode,
        "bias_resistance_ohm": bias_resistance_ohm,
        "input_differential": input_differential,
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
    if vdd <= 0 or vdd > 1.95:
        raise ValueError("vdd must be in the SKY130 1.8 V MOS model range (0, 1.95] V.")
    if not 0 < input_common_mode < vdd:
        raise ValueError("input_common_mode must be between ground and vdd.")
    if not 0 < input_differential < 0.1:
        raise ValueError("input_differential must be in (0, 0.1) V.")
    if bias_resistance_ohm <= 0:
        raise ValueError("bias_resistance_ohm must be positive.")
    if min(transistor_length_um, input_width_um, load_width_um, tail_width_um) <= 0:
        raise ValueError("All transistor dimensions must be positive.")
    if load_capacitance_f < 0:
        raise ValueError("load_capacitance_f must be non-negative.")
    if input_common_mode + input_differential / 2 > vdd:
        raise ValueError("Positive input exceeds the configured supply rail.")
    if input_common_mode - input_differential / 2 < 0:
        raise ValueError("Negative input falls below ground.")

    _pdk_dir, library_path = _resolve_sky130_spice_library(pdk_root)
    bias_geometry = sky130_res_high_po_geometry(bias_resistance_ohm)
    length = _number(transistor_length_um) + "u"
    win = _number(input_width_um) + "u"
    wload = _number(load_width_um) + "u"
    wtail = _number(tail_width_um) + "u"
    vinp = input_common_mode + input_differential / 2
    vinm = input_common_mode - input_differential / 2

    lines = [
        "* Neural2Silicon experimental SKY130 six-MOS OTA with integrated bias mirror.",
        "* Signal path: foundry NMOS differential-pair and PMOS current-mirror subcircuits.",
        "* Bias: PDK P+ poly resistor + diode-connected NMOS current mirror.",
        "* Limitation: single-stage OTA; closed-loop TIA is not yet integrated.",
        f'.lib "{library_path}" {corner}',
        ".option numdgt=12",
        ".temp 27",
        f"VDD vdd 0 DC {_number(vdd)}",
        f"VINP inp 0 DC {_number(vinp)} AC 0.5 0 SIN({_number(vinp)} 0.5m 100k)",
        f"VINM inm 0 DC {_number(vinm)} AC 0.5 180 SIN({_number(vinm)} 0.5m 100k 0 0 180)",

        "",
        "* PDK resistor and diode-connected NMOS establish the tail-current reference.",
        f"X_BIAS_RES vdd vbias 0 sky130_fd_pr__res_high_po w={_number(bias_geometry['width_um'])}u l={_number(bias_geometry['length_um'])}u",
        f"X_NBIAS vbias vbias 0 0 sky130_fd_pr__nfet_01v8 l={length} w={wtail}",
        "",
        "* PMOS 1: diode-connected reference branch; PMOS 2: mirror output.",
        f"X_PLOAD_REF nref nref vdd vdd sky130_fd_pr__pfet_01v8 l={length} w={wload}",
        f"X_PLOAD_OUT out nref vdd vdd sky130_fd_pr__pfet_01v8 l={length} w={wload}",
        "* NMOS differential input pair and transistor-level tail sink.",
        f"X_NINP nref inp tail 0 sky130_fd_pr__nfet_01v8 l={length} w={win}",
        f"X_NINM out inm tail 0 sky130_fd_pr__nfet_01v8 l={length} w={win}",
        f"X_NTAIL tail vbias 0 0 sky130_fd_pr__nfet_01v8 l={length} w={wtail}",
        "* Tail transistor mirrors the diode-connected bias device.",
        f"C_LOAD out 0 {_number(load_capacitance_f)}",
        "",
        ".control",
        "set noaskquit",
        "set wr_singlescale",
        "op",
        "print v(out)",
        "print v(nref)",
        "print v(tail)",
        "* Differential AC input is 1 V: +0.5 V at inp and -0.5 V at inm.",
        "ac dec 40 1 100Meg",
        "* With a 1 V differential stimulus, v(out) is the complex open-loop gain.",
        "let gain_real = real(v(out))",
        "let gain_imag = imag(v(out))",
        "wrdata ota_ac.dat frequency gain_real gain_imag",
        "tran 1n 10u",
        "wrdata ota_tran.dat time v(inp) v(inm) v(out)",
        "quit",
        ".endc",
        ".end",
    ]
    deck = "\n".join(lines) + "\n"
    report: dict[str, object] = {
        "schema": "n2s.sky130-ota/v1",
        "backend": "sky130_ota_with_mos_bias_mirror",
        "corner": corner,
        "model_library": str(library_path),
        "mos_subcircuits": [
            "sky130_fd_pr__nfet_01v8",
            "sky130_fd_pr__pfet_01v8",
        ],
        "transistor_count": 6,
        "resistor_count": 1,
        "topology": "NMOS differential pair, PMOS active load, and diode-connected NMOS tail-current mirror",
        "biasing": {
            "implementation": "pdk_pplus_poly_resistor_and_diode_connected_nmos_current_mirror",
            "bias_resistance_ohm": float(bias_resistance_ohm),
            "bias_resistor_geometry": bias_geometry,
            "tail_to_reference_mosfet_ratio": 1.0,
        },
        "supply_v": float(vdd),
        "input_common_mode_v": float(input_common_mode),
        "input_differential_v": float(input_differential),
        "ac_excitation": {
            "type": "differential",
            "positive_input_ac_v": 0.5,
            "negative_input_ac_v": 0.5,
            "negative_input_phase_deg": 180.0,
            "differential_ac_v": 1.0,
            "reported_response": "complex open-loop voltage gain (real and imaginary parts)",
        },
        "load_capacitance_f": float(load_capacitance_f),
        "analyses": ["operating_point", "ac", "transient"],
        "simulation_performed": False,
        "limitations": [
            "bias current uses a resistor-fed diode-connected NMOS mirror; mismatch, startup and PVT behavior still require characterization",
            "single-stage OTA; closed-loop TIA integration and compensation remain outstanding",
            "no measured gain, bandwidth, phase margin, noise, mismatch or silicon validation",
            "device sizing is an initial characterization point, not a qualified design",
        ],
    }
    return deck, report
