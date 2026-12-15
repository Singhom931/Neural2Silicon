"""Generic finite-gain op-amp front-end model for N2S copper crossbars."""
from __future__ import annotations
import math
from typing import Any
import numpy as np

def generate_nonideal_frontend_spice_deck(
    design: dict[str, Any], input_vector: np.ndarray, *,
    input_voltage_scale_v: float = 1e-3, transimpedance_ohm: float = 10.0,
    input_driver_resistance_ohm: float = 0.01, opamp_open_loop_gain: float = 1e5,
    opamp_gain_bandwidth_hz: float = 10e6, opamp_output_resistance_ohm: float = 20.0,
    output_load_resistance_ohm: float = 10e3, feedback_capacitance_f: float = 1e-12,
) -> tuple[str, dict[str, Any]]:
    """Generate a one-pole finite-Aol/GBW TIA deck; not a vendor model."""
    vector=np.asarray(input_vector,dtype=np.float64).reshape(-1)
    rows,cols=map(int,design["matrix_shape"])
    if vector.size!=cols: raise ValueError(f"input_vector has {vector.size} values; expected {cols}.")
    if not np.all(np.isfinite(vector)): raise ValueError("input_vector must be finite.")
    params=locals().copy()
    vals={k:params[k] for k in ("input_voltage_scale_v","transimpedance_ohm","input_driver_resistance_ohm","opamp_open_loop_gain","opamp_gain_bandwidth_hz","opamp_output_resistance_ohm","output_load_resistance_ohm","feedback_capacitance_f")}
    for k,v in vals.items():
        if not math.isfinite(float(v)): raise ValueError(f"{k} must be finite.")
    for k in ("input_voltage_scale_v","transimpedance_ohm","opamp_open_loop_gain","opamp_gain_bandwidth_hz","output_load_resistance_ohm"):
        if vals[k]<=0: raise ValueError(f"{k} must be positive.")
    if vals["input_driver_resistance_ohm"]<0 or vals["opamp_output_resistance_ohm"]<0 or vals["feedback_capacitance_f"]<0:
        raise ValueError("Resistances and feedback capacitance cannot be negative.")
    if opamp_open_loop_gain<=1: raise ValueError("opamp_open_loop_gain must exceed unity.")
    fp=opamp_gain_bandwidth_hz/opamp_open_loop_gain
    rdom=1e6; cdom=1/(2*math.pi*fp*rdom); gm=opamp_open_loop_gain/rdom
    lines=["* N2S finite-gain analog front-end exploration deck.","* Generic one-pole op-amp TIA model; no vendor/stability qualification.",".option numdgt=12",".temp 20",""]
    for j,x in enumerate(vector):
        lines.append(f"V_IN_{j} src_{j} 0 DC {input_voltage_scale_v*x:.12g}")
        lines.append(f"R_DRV_{j} src_{j} vin_{j} {input_driver_resistance_ohm:.12g}" if input_driver_resistance_ohm else f"V_LINK_{j} src_{j} vin_{j} DC 0")
    cells={(int(c["output_index"]),int(c["input_index"])):c for c in design["cells"]}
    if set(cells)!={(i,j) for i in range(rows) for j in range(cols)}: raise ValueError("Missing or duplicate matrix cells.")
    for i in range(rows):
        for j in range(cols):
            c=cells[(i,j)]
            lines += [f"R_P_{i}_{j} vin_{j} sum_p_{i} {float(c['positive']['actual_resistance_ohm']):.12g}",f"R_N_{i}_{j} vin_{j} sum_n_{i} {float(c['negative']['actual_resistance_ohm']):.12g}"]
        for pol in ("P","N"):
            sn=f"sum_{pol.lower()}_{i}"; out=f"out_{pol.lower()}_{i}"; internal=f"amp_int_{pol.lower()}_{i}"; buf=f"amp_buf_{pol.lower()}_{i}"
            lines += [f"G_AMP_{pol}_{i} {internal} 0 {sn} 0 {gm:.12g}",f"R_DOM_{pol}_{i} {internal} 0 {rdom:.12g}",f"C_DOM_{pol}_{i} {internal} 0 {cdom:.12g}",f"E_BUF_{pol}_{i} {buf} 0 {internal} 0 1",f"R_OUT_{pol}_{i} {buf} {out} {opamp_output_resistance_ohm:.12g}",f"R_FB_{pol}_{i} {out} {sn} {transimpedance_ohm:.12g}",f"R_LOAD_{pol}_{i} {out} 0 {output_load_resistance_ohm:.12g}"]
            if feedback_capacitance_f: lines.append(f"C_FB_{pol}_{i} {out} {sn} {feedback_capacitance_f:.12g}")
        lines += [f"B_DIFF_{i} out_diff_{i} 0 V = {{V(out_n_{i}) - V(out_p_{i})}}",f"R_DIFF_LOAD_{i} out_diff_{i} 0 {output_load_resistance_ohm:.12g}"]
    weights=np.asarray(design["reconstructed_weights_after_length_quantization"],dtype=np.float64)
    scale=float(design["conductance_scale_siemens_per_weight"])
    ref=transimpedance_ohm*input_voltage_scale_v*scale*(weights@vector)
    lines += ["",".control","set noaskquit","op"]+[f"print v(out_diff_{i})" for i in range(rows)]+["quit",".endc",".end",""]
    return "\n".join(lines),{
        "schema":"n2s.pcb-copper-nonideal-frontend/v1","model":"single_pole_finite_gain_voltage_controlled_opamp",
        "matrix_shape":[rows,cols],"output_nodes":[f"out_diff_{i}" for i in range(rows)],
        "ideal_quantized_geometry_reference_output_v":ref.tolist(),
        "parameters":{**{k:float(v) for k,v in vals.items()},"dominant_pole_hz":fp,"dominant_node_resistance_ohm":rdom,"dominant_node_capacitance_f":cdom,"opamp_transconductance_siemens":gm},
        "included_effects":["finite source resistance","finite op-amp open-loop gain and GBW","op-amp output resistance","output load","feedback capacitance","geometry-derived copper resistance"],
        "omitted_effects":["vendor-specific behavior and verified phase margin","slew rate, rails and common-mode range","offset, bias current, noise, PSRR and CMRR","distributed parasitics and thermal/manufacturing variation"],
        "simulation_performed":False}
