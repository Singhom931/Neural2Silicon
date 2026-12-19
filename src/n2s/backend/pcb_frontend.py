"""Generic finite-gain op-amp front-end model for N2S copper crossbars."""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any
import numpy as np

def generate_nonideal_frontend_spice_deck(
    design: dict[str, Any], input_vector: np.ndarray, *,
    input_voltage_scale_v: float = 1e-3, transimpedance_ohm: float = 10.0,
    input_driver_resistance_ohm: float = 0.01, opamp_open_loop_gain: float = 1e5,
    opamp_gain_bandwidth_hz: float = 10e6, opamp_output_resistance_ohm: float = 20.0,
    output_load_resistance_ohm: float = 10e3, feedback_capacitance_f: float = 1e-12,
    ac_input_voltage_scale_v: float | None = None,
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
    if ac_input_voltage_scale_v is not None and (not math.isfinite(float(ac_input_voltage_scale_v)) or ac_input_voltage_scale_v <= 0):
        raise ValueError("ac_input_voltage_scale_v must be finite and positive when enabled.")
    fp=opamp_gain_bandwidth_hz/opamp_open_loop_gain
    rdom=1e6; cdom=1/(2*math.pi*fp*rdom); gm=opamp_open_loop_gain/rdom
    lines=["* N2S finite-gain analog front-end exploration deck.","* Generic one-pole op-amp TIA model; no vendor/stability qualification.",".option numdgt=12",".temp 20",""]
    for j,x in enumerate(vector):
        source = f"V_IN_{j} src_{j} 0 DC {input_voltage_scale_v*x:.12g}"
        if ac_input_voltage_scale_v is not None:
            source += f" AC {ac_input_voltage_scale_v*x:.12g}"
        lines.append(source)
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
    control_lines=["",".control","set noaskquit","op"]+[f"print v(out_diff_{i})" for i in range(rows)]
    if ac_input_voltage_scale_v is not None:
        control_lines.append("ac dec 100 1 100Meg")
        for i in range(rows):
            control_lines += [
                f"let tia_mag_{i} = mag(v(out_diff_{i}))",
                f"let tia_db_{i} = db(v(out_diff_{i}))",
                f"wrdata tia_ac_response_{i}.csv frequency tia_mag_{i} tia_db_{i}",
            ]
    control_lines += ["quit",".endc",".end",""]
    lines += control_lines
    return "\n".join(lines),{
        "schema":"n2s.pcb-copper-nonideal-frontend/v1","model":"single_pole_finite_gain_voltage_controlled_opamp",
        "matrix_shape":[rows,cols],"output_nodes":[f"out_diff_{i}" for i in range(rows)],
        "ideal_quantized_geometry_reference_output_v":ref.tolist(),
        "parameters":{**{k:float(v) for k,v in vals.items()},"dominant_pole_hz":fp,"dominant_node_resistance_ohm":rdom,"dominant_node_capacitance_f":cdom,"opamp_transconductance_siemens":gm},
        "included_effects":["finite source resistance","finite op-amp open-loop gain and GBW","op-amp output resistance","output load","feedback capacitance","geometry-derived copper resistance"],
        "omitted_effects":["vendor-specific behavior and verified phase margin","slew rate, rails and common-mode range","offset, bias current, noise, PSRR and CMRR","distributed parasitics and thermal/manufacturing variation"],
        "ac_characterization": {
            "enabled": ac_input_voltage_scale_v is not None,
            "input_voltage_scale_v": None if ac_input_voltage_scale_v is None else float(ac_input_voltage_scale_v),
            "frequency_range_hz": [1.0, 100e6] if ac_input_voltage_scale_v is not None else None,
            "points_per_decade": 100 if ac_input_voltage_scale_v is not None else None,
            "output_files": [f"tia_ac_response_{i}.csv" for i in range(rows)] if ac_input_voltage_scale_v is not None else [],
            "scope": "small-signal end-to-end response for the supplied input vector; not a loop-gain or phase-margin measurement",
        },
        "simulation_performed":False}


def generate_vendor_opamp_tia_characterization_deck(
    model_file: str,
    subcircuit_name: str,
    *,
    instance_pin_order: tuple[str, ...] = ("inp", "inn", "vplus", "vminus", "out"),
    supply_positive_v: float = 5.0,
    supply_negative_v: float = -5.0,
    feedback_resistance_ohm: float = 10_000.0,
    feedback_capacitance_f: float = 10e-12,
    load_resistance_ohm: float = 10_000.0,
    ac_test_current_a: float = 1e-6,
    transient_peak_current_a: float = 1e-6,
    transient_rise_time_s: float = 1e-9,
    transient_width_s: float = 5e-6,
    transient_period_s: float = 10e-6,
    transient_stop_s: float = 50e-6,
    transient_step_s: float = 10e-9,
) -> tuple[str, dict[str, Any]]:
    """Build AC/transient TIA testbench around an explicitly supplied op-amp model.

    The caller must verify the vendor subcircuit's actual pin order and supply
    requirements. This adapter deliberately does not guess a device or pinout.
    The model's nonlinear rails, slew behavior, noise and compensation are only
    represented if they exist in the supplied vendor macromodel.
    """
    model_path = Path(model_file).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Op-amp SPICE model not found: {model_path}")
    if not subcircuit_name or not subcircuit_name.replace("_", "").isalnum():
        raise ValueError("subcircuit_name must be a simple SPICE identifier.")
    if len(instance_pin_order) != 5 or len(set(instance_pin_order)) != 5:
        raise ValueError("instance_pin_order must contain five unique pin labels.")
    if set(instance_pin_order) != {"inp", "inn", "vplus", "vminus", "out"}:
        raise ValueError("Pin labels must be inp, inn, vplus, vminus and out.")

    numeric = {
        "supply_positive_v": supply_positive_v,
        "supply_negative_v": supply_negative_v,
        "feedback_resistance_ohm": feedback_resistance_ohm,
        "feedback_capacitance_f": feedback_capacitance_f,
        "load_resistance_ohm": load_resistance_ohm,
        "ac_test_current_a": ac_test_current_a,
        "transient_peak_current_a": transient_peak_current_a,
        "transient_rise_time_s": transient_rise_time_s,
        "transient_width_s": transient_width_s,
        "transient_period_s": transient_period_s,
        "transient_stop_s": transient_stop_s,
        "transient_step_s": transient_step_s,
    }
    for name, value in numeric.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if supply_positive_v <= 0 or supply_negative_v >= 0:
        raise ValueError("Use a positive supply rail and a negative supply rail.")
    for name in ("feedback_resistance_ohm", "load_resistance_ohm",
                 "ac_test_current_a", "transient_peak_current_a",
                 "transient_rise_time_s", "transient_width_s",
                 "transient_period_s", "transient_stop_s", "transient_step_s"):
        if numeric[name] <= 0:
            raise ValueError(f"{name} must be positive.")
    if feedback_capacitance_f < 0:
        raise ValueError("feedback_capacitance_f cannot be negative.")
    if transient_width_s + 2 * transient_rise_time_s >= transient_period_s:
        raise ValueError("Transient pulse width and edges must fit within its period.")
    if transient_step_s >= transient_stop_s:
        raise ValueError("Transient step must be smaller than stop time.")

    nodes = {
        "inp": "0",
        "inn": "sum",
        "vplus": "vcc",
        "vminus": "vee",
        "out": "out",
    }
    ordered_nodes = " ".join(nodes[pin] for pin in instance_pin_order)
    model_bytes = model_path.read_bytes()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    lines = [
        "* N2S vendor-model TIA characterization testbench.",
        "* Verify the supplied model's pin order and supply limits before use.",
        f'.include "{model_path.as_posix()}"',
        ".option numdgt=12",
        ".temp 27",
        f"VCC vcc 0 DC {supply_positive_v:.12g}",
        f"VEE vee 0 DC {supply_negative_v:.12g}",
        f"XU1 {ordered_nodes} {subcircuit_name}",
        f"RF out sum {feedback_resistance_ohm:.12g}",
    ]
    if feedback_capacitance_f:
        lines.append(f"CF out sum {feedback_capacitance_f:.12g}")
    lines += [
        f"RL out 0 {load_resistance_ohm:.12g}",
        f"IAC 0 sum DC 0 AC {ac_test_current_a:.12g}",
        (
            f"ITRAN 0 sum PULSE(0 {transient_peak_current_a:.12g} "
            f"1u {transient_rise_time_s:.12g} {transient_rise_time_s:.12g} "
            f"{transient_width_s:.12g} {transient_period_s:.12g})"
        ),
        ".control",
        "set noaskquit",
        "op",
        "print v(out)",
        "ac dec 100 1 100Meg",
        "let tia_mag = mag(v(out))",
        "let tia_db = db(v(out))",
        "wrdata tia_ac_response.csv frequency tia_mag tia_db",
        "tran {0:.12g} {1:.12g}".format(transient_step_s, transient_stop_s),
        "wrdata tia_transient_response.csv time v(out)",
        "quit",
        ".endc",
        ".end",
        "",
    ]
    return "\n".join(lines), {
        "schema": "n2s.vendor-opamp-tia-characterization/v1",
        "model_file": str(model_path),
        "model_sha256": model_sha256,
        "model_size_bytes": len(model_bytes),
        "model_provenance": "SHA-256 of the exact model file bytes included by this deck",
        "subcircuit_name": subcircuit_name,
        "instance_pin_order": list(instance_pin_order),
        "supply_positive_v": float(supply_positive_v),
        "supply_negative_v": float(supply_negative_v),
        "feedback_resistance_ohm": float(feedback_resistance_ohm),
        "feedback_capacitance_f": float(feedback_capacitance_f),
        "load_resistance_ohm": float(load_resistance_ohm),
        "ac_test_current_a": float(ac_test_current_a),
        "transient_peak_current_a": float(transient_peak_current_a),
        "analyses": ["operating_point", "ac_1hz_to_100mhz", "transient_pulse"],
        "outputs": ["tia_ac_response.csv", "tia_transient_response.csv"],
        "limitations": [
            "The supplied subcircuit pin order and supply limits must be checked against its vendor documentation.",
            "No device is selected by this adapter; the model file is supplied by the user or a later device-selection step.",
            "Noise, distortion, phase margin and rail recovery are only characterized if suitable analyses are added for the chosen model.",
            "PCB parasitics, real load and layout-dependent stability are not included in this standalone testbench.",
        ],
    }



def estimate_feedback_resistor_thermal_noise(
    resistance_ohm: float,
    bandwidth_hz: float,
    *,
    temperature_k: float = 300.0,
) -> dict[str, Any]:
    """Estimate ideal feedback-resistor Johnson noise for a TIA.

    The output-voltage density is sqrt(4 k T R); the equivalent input-current
    density is sqrt(4 k T / R). Integrated values assume white noise across
    the requested rectangular bandwidth. Amplifier, driver, PCB and ADC noise,
    filtering, and noise gain are deliberately excluded.
    """
    boltzmann = 1.380649e-23
    values = {
        "resistance_ohm": resistance_ohm,
        "bandwidth_hz": bandwidth_hz,
        "temperature_k": temperature_k,
    }
    for name, value in values.items():
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    voltage_density = math.sqrt(4.0 * boltzmann * temperature_k * resistance_ohm)
    current_density = math.sqrt(4.0 * boltzmann * temperature_k / resistance_ohm)
    root_bandwidth = math.sqrt(bandwidth_hz)
    return {
        "schema": "n2s.feedback-resistor-thermal-noise/v1",
        "resistance_ohm": float(resistance_ohm),
        "bandwidth_hz": float(bandwidth_hz),
        "temperature_k": float(temperature_k),
        "output_voltage_noise_density_v_per_sqrt_hz": voltage_density,
        "equivalent_input_current_noise_density_a_per_sqrt_hz": current_density,
        "integrated_output_voltage_noise_rms_v": voltage_density * root_bandwidth,
        "integrated_equivalent_input_current_noise_rms_a": current_density * root_bandwidth,
        "scope": "ideal feedback-resistor Johnson noise only; not total TIA noise or a qualification result",
    }


def summarize_vendor_tia_ac_response(
    frequency_hz: np.ndarray,
    output_magnitude_v: np.ndarray,
    *,
    input_current_a: float,
) -> dict[str, Any]:
    """Summarize a vendor-model TIA AC sweep without claiming loop stability.

    The input is the magnitude of the TIA output voltage for a known AC
    current injected at the summing node. The returned bandwidth is the first
    -3 dB crossing relative to the low-frequency transimpedance estimate.
    This is a closed-loop transfer measurement, not loop gain or phase margin.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    magnitude = np.asarray(output_magnitude_v, dtype=np.float64).reshape(-1)
    if frequency.size < 3 or magnitude.size != frequency.size:
        raise ValueError("AC response requires at least three matching frequency and magnitude samples.")
    if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(magnitude)):
        raise ValueError("AC response samples must be finite.")
    if np.any(frequency <= 0) or np.any(np.diff(frequency) <= 0):
        raise ValueError("AC frequencies must be positive and strictly increasing.")
    if np.any(magnitude < 0):
        raise ValueError("AC output magnitudes cannot be negative.")
    if not math.isfinite(float(input_current_a)) or input_current_a <= 0:
        raise ValueError("input_current_a must be finite and positive.")

    low_frequency_voltage = float(np.median(magnitude[: min(3, magnitude.size)]))
    if low_frequency_voltage <= 0:
        raise ValueError("Low-frequency AC output magnitude must be positive.")
    low_frequency_gain = low_frequency_voltage / float(input_current_a)
    threshold = low_frequency_voltage / math.sqrt(2.0)
    crossings = np.flatnonzero(magnitude <= threshold)
    bandwidth = None
    if crossings.size:
        index = int(crossings[0])
        if index == 0:
            bandwidth = float(frequency[0])
        else:
            # Interpolate the -3 dB crossing in log-frequency/log-magnitude
            # space, appropriate for a logarithmic AC sweep.
            x0, x1 = math.log10(frequency[index - 1]), math.log10(frequency[index])
            y0, y1 = math.log10(max(magnitude[index - 1], np.finfo(float).tiny)), math.log10(max(magnitude[index], np.finfo(float).tiny))
            target = math.log10(threshold)
            fraction = 0.0 if y1 == y0 else (target - y0) / (y1 - y0)
            bandwidth = float(10 ** (x0 + fraction * (x1 - x0)))
    peak_gain = float(np.max(magnitude) / input_current_a)
    return {
        "schema": "n2s.vendor-tia-ac-summary/v1",
        "low_frequency_transimpedance_ohm": low_frequency_gain,
        "minus_3db_bandwidth_hz": bandwidth,
        "peak_transimpedance_ohm": peak_gain,
        "peaking_db": float(20.0 * math.log10(peak_gain / low_frequency_gain)),
        "sample_count": int(frequency.size),
        "measurement_scope": "closed-loop TIA transfer response; not loop gain, phase margin or stability proof",
    }


def summarize_vendor_tia_transient_response(
    time_s: np.ndarray,
    output_voltage_v: np.ndarray,
    *,
    settling_tolerance_fraction: float = 0.02,
) -> dict[str, Any]:
    """Summarize a TIA step response with final value, overshoot and settling.

    Settling time is the first sample after which every remaining sample is
    inside the requested band around the median of the final 10% of samples.
    """
    time = np.asarray(time_s, dtype=np.float64).reshape(-1)
    voltage = np.asarray(output_voltage_v, dtype=np.float64).reshape(-1)
    if time.size < 3 or voltage.size != time.size:
        raise ValueError("Transient response requires at least three matching time and voltage samples.")
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(voltage)):
        raise ValueError("Transient response samples must be finite.")
    if time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError("Transient times must be non-negative and strictly increasing.")
    if not math.isfinite(float(settling_tolerance_fraction)) or not 0 < settling_tolerance_fraction < 1:
        raise ValueError("settling_tolerance_fraction must be finite and between zero and one.")

    tail_count = max(3, int(math.ceil(voltage.size * 0.1)))
    final_value = float(np.median(voltage[-tail_count:]))
    scale = abs(final_value)
    if scale <= np.finfo(float).eps:
        raise ValueError("Transient final value must be non-zero to calculate relative settling and overshoot.")
    band = settling_tolerance_fraction * scale
    inside = np.abs(voltage - final_value) <= band
    settled_from_here = np.logical_and.accumulate(inside[::-1])[::-1]
    settling_indices = np.flatnonzero(settled_from_here)
    settling_time = float(time[int(settling_indices[0])]) if settling_indices.size else None
    peak_magnitude = float(np.max(np.abs(voltage)))
    response_direction = 1.0 if final_value > 0 else -1.0
    peak_directional = float(np.max(response_direction * voltage))
    overshoot = max(0.0, (peak_directional - scale) / scale * 100.0)
    return {
        "schema": "n2s.vendor-tia-transient-summary/v1",
        "final_output_voltage_v": final_value,
        "peak_absolute_output_voltage_v": peak_magnitude,
        "peak_in_final_polarity_v": peak_directional,
        "overshoot_percent": float(overshoot),
        "settling_tolerance_fraction": float(settling_tolerance_fraction),
        "settling_time_s": settling_time,
        "sample_count": int(time.size),
        "measurement_scope": "closed-loop step response; does not establish loop gain or phase margin",
    }


def summarize_vendor_tia_pulse_response(
    time_s: np.ndarray,
    output_voltage_v: np.ndarray,
    *,
    pulse_start_s: float,
    pulse_end_s: float,
    settling_tolerance_fraction: float = 0.02,
    baseline_window_fraction: float = 0.1,
) -> dict[str, Any]:
    """Summarize a finite-pulse response against its pre-pulse baseline.

    Reports the baseline, peak excursion, peak time, and recovery time after
    pulse end. Recovery is measured against a band scaled to the peak excursion,
    avoiding division by a near-zero final baseline. This is not a step-response
    overshoot or a loop-stability measurement.
    """
    time = np.asarray(time_s, dtype=np.float64).reshape(-1)
    voltage = np.asarray(output_voltage_v, dtype=np.float64).reshape(-1)
    if time.size < 5 or voltage.size != time.size:
        raise ValueError("Pulse response requires at least five matching time and voltage samples.")
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(voltage)):
        raise ValueError("Pulse response samples must be finite.")
    if time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError("Pulse times must be non-negative and strictly increasing.")
    if not (math.isfinite(float(pulse_start_s)) and math.isfinite(float(pulse_end_s))
            and 0 <= pulse_start_s < pulse_end_s <= time[-1]):
        raise ValueError("Pulse start/end must be finite, ordered, and within the sampled time range.")
    if not math.isfinite(float(settling_tolerance_fraction)) or not 0 < settling_tolerance_fraction < 1:
        raise ValueError("settling_tolerance_fraction must be finite and between zero and one.")
    if not math.isfinite(float(baseline_window_fraction)) or not 0 < baseline_window_fraction <= 0.5:
        raise ValueError("baseline_window_fraction must be finite and in (0, 0.5].")

    pre = np.flatnonzero(time < pulse_start_s)
    if pre.size < 3:
        raise ValueError("Pulse response requires at least three pre-pulse baseline samples.")
    baseline_count = max(3, int(math.ceil(pre.size * baseline_window_fraction)))
    baseline = float(np.median(voltage[pre[-baseline_count:]]))
    excursion = voltage - baseline
    pulse_region = (time >= pulse_start_s) & (time <= pulse_end_s)
    pulse_indices = np.flatnonzero(pulse_region)
    if pulse_indices.size < 2:
        raise ValueError("Pulse interval must contain at least two samples.")
    local = pulse_indices[int(np.argmax(np.abs(excursion[pulse_indices])))]
    peak_excursion = float(excursion[local])
    peak_absolute_excursion = abs(peak_excursion)
    if peak_absolute_excursion <= np.finfo(float).eps:
        raise ValueError("Pulse response has no measurable excursion from its baseline.")
    band = settling_tolerance_fraction * peak_absolute_excursion
    post = np.flatnonzero(time >= pulse_end_s)
    post_inside = np.abs(excursion[post]) <= band
    recovered = np.logical_and.accumulate(post_inside[::-1])[::-1]
    recovery_indices = np.flatnonzero(recovered)
    recovery_time = float(time[post[recovery_indices[0]]]) if recovery_indices.size else None
    return {
        "schema": "n2s.vendor-tia-pulse-summary/v1",
        "baseline_voltage_v": baseline,
        "peak_excursion_v": peak_excursion,
        "peak_absolute_excursion_v": peak_absolute_excursion,
        "peak_time_s": float(time[local]),
        "pulse_start_s": float(pulse_start_s),
        "pulse_end_s": float(pulse_end_s),
        "recovery_time_after_pulse_end_s": (
            max(0.0, recovery_time - float(pulse_end_s))
            if recovery_time is not None else None
        ),
        "recovery_time_s": recovery_time,
        "recovery_tolerance_fraction_of_peak": float(settling_tolerance_fraction),
        "sample_count": int(time.size),
        "measurement_scope": "finite-pulse response and baseline recovery; not step overshoot, loop gain, or phase margin",
    }


def parse_ngspice_complex_ac_wrdata(
    file_path: str | Path,
    *,
    vector_names: tuple[str, ...],
) -> dict[str, Any]:
    """Parse an ngspice wrdata AC table into complex phasor vectors.

    The accepted table layout is one frequency column followed by a real/imaginary
    column pair for each requested vector, in the same order as vector_names.
    This is intentionally strict: callers must arrange their deck's wrdata
    command to emit that layout rather than relying on guessed column offsets.
    The function parses data only; it does not run ngspice or establish that the
    supplied vectors are the correct Tian injection measurements.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ngspice AC data file does not exist: {path}")
    if not isinstance(vector_names, tuple) or not vector_names:
        raise ValueError("vector_names must be a non-empty tuple of unique names.")
    if any(not isinstance(name, str) or not name.strip() for name in vector_names):
        raise ValueError("vector_names must contain non-empty strings.")
    if len(set(vector_names)) != len(vector_names):
        raise ValueError("vector_names must be unique.")
    try:
        table = np.loadtxt(path, dtype=np.float64, comments=("#", "*"), ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not parse numeric ngspice AC data in {path}.") from exc
    expected_columns = 1 + 2 * len(vector_names)
    if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] != expected_columns:
        raise ValueError(
            f"ngspice AC table must contain at least two rows and exactly "
            f"{expected_columns} columns (frequency plus real/imaginary pairs)."
        )
    if not np.all(np.isfinite(table)):
        raise ValueError("ngspice AC table contains NaN or infinite values.")
    frequency = table[:, 0].copy()
    if np.any(frequency <= 0.0) or np.any(np.diff(frequency) <= 0.0):
        raise ValueError("ngspice AC frequencies must be positive and strictly increasing.")
    vectors: dict[str, list[complex]] = {}
    for index, name in enumerate(vector_names):
        real_column = 1 + 2 * index
        imaginary_column = real_column + 1
        vectors[name] = (table[:, real_column] + 1j * table[:, imaginary_column]).astype(np.complex128).tolist()
    return {
        "schema": "n2s.ngspice-complex-ac-data/v1",
        "frequency_hz": frequency.tolist(),
        "phasors": vectors,
        "vector_names": list(vector_names),
        "sample_count": int(frequency.size),
        "source_file": str(path),
        "column_layout": "frequency_hz, then real/imaginary pairs in vector_names order",
        "measurement_scope": (
            "numeric AC data parsing only; vector identity, injection topology, "
            "source-current sign convention and loop-isolation validity are caller responsibilities"
        ),
    }



def generate_tian_reference_decks(
    *,
    open_loop_gain: float = 10.0,
    first_pole_hz: float = 1e3,
    second_pole_hz: float = 1e4,
    reference_voltage_v: float = 0.5,
    start_frequency_hz: float = 1.0,
    stop_frequency_hz: float = 1e7,
    points_per_decade: int = 100,
) -> dict[str, Any]:
    """Generate a portable two-pole unity-feedback Tian reference pair.

    The behavioral amplifier has the known open-loop response
    A(s) = open_loop_gain / ((1+s/w1)*(1+s/w2)). The voltage-injection
    and current-injection decks are otherwise identical and retain the
    same DC feedback path. Their source orientations match the N2S/ADI
    convention: the measured Tian quantities use -I(Vinj) and V(nfb).

    This is a method-validation fixture, not a model of a physical op amp.
    Positive gain gives a stable negative-feedback reference; negative gain
    gives a deliberately positive-feedback unstable reference.
    """
    numeric = {
        "open_loop_gain": open_loop_gain,
        "first_pole_hz": first_pole_hz,
        "second_pole_hz": second_pole_hz,
        "reference_voltage_v": reference_voltage_v,
        "start_frequency_hz": start_frequency_hz,
        "stop_frequency_hz": stop_frequency_hz,
    }
    for name, value in numeric.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if open_loop_gain == 0:
        raise ValueError("open_loop_gain must be non-zero.")
    if first_pole_hz <= 0 or second_pole_hz <= 0:
        raise ValueError("Reference pole frequencies must be positive.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if not isinstance(points_per_decade, int) or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    resistance_ohm = 1e3
    first_capacitance_f = 1.0 / (2.0 * math.pi * resistance_ohm * first_pole_hz)
    second_capacitance_f = 1.0 / (2.0 * math.pi * resistance_ohm * second_pole_hz)

    def make_deck(source_mode: str) -> str:
        voltage_ac = 1.0 if source_mode == "voltage" else 0.0
        current_ac = 1.0 if source_mode == "current" else 0.0
        output_file = (
            "voltage_injection_ac.dat"
            if source_mode == "voltage"
            else "current_injection_ac.dat"
        )
        lines = [
            "* N2S portable Tian dual-injection reference circuit.",
            "* Behavioral two-pole amplifier; validation fixture only.",
            f".param A0={open_loop_gain:.16g}",
            f"VREF vin 0 DC {reference_voltage_v:.16g}",
            "EAMP1 n1 0 vin nfb {A0}",
            f"RPOLE1 n1 n1p {resistance_ohm:.16g}",
            f"CPOLE1 n1p 0 {first_capacitance_f:.16g}",
            "EAMP2 n2 0 n1p 0 1",
            f"RPOLE2 n2 out {resistance_ohm:.16g}",
            f"CPOLE2 out 0 {second_capacitance_f:.16g}",
            f"Vinj nfb out DC 0 AC {voltage_ac:.1f}",
            f"Iinj 0 nfb DC 0 AC {current_ac:.1f}",
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            "op",
            "ac dec {} {} {}".format(
                points_per_decade, start_frequency_hz, stop_frequency_hz
            ),
            f"wrdata {output_file} i(Vinj) v(nfb)",
            "quit",
            ".endc",
            ".end",
            "",
        ]
        return "\n".join(lines)

    return {
        "schema": "n2s.tian-reference-decks/v1",
        "open_loop_gain": float(open_loop_gain),
        "first_pole_hz": float(first_pole_hz),
        "second_pole_hz": float(second_pole_hz),
        "reference_voltage_v": float(reference_voltage_v),
        "expected_return_ratio": (
            "A0 / ((1 + s/(2*pi*first_pole_hz)) * "
            "(1 + s/(2*pi*second_pole_hz)))"
        ),
        "voltage_injection_deck": make_deck("voltage"),
        "current_injection_deck": make_deck("current"),
        "measurement_mapping": {
            "A": "-I(Vinj) from current-injection run",
            "B": "-I(Vinj) from voltage-injection run",
            "C": "V(nfb) from current-injection run",
            "D": "V(nfb) from voltage-injection run",
        },
        "scope": (
            "Portable behavioral two-pole reference for validating ngspice "
            "phasor extraction, source-current orientation and Tian algebra; "
            "not a vendor amplifier or physical circuit model."
        ),
        "simulation_performed": False,
    }


def run_tian_dual_injection_analysis(
    voltage_injection_deck_path: str | Path,
    current_injection_deck_path: str | Path,
    output_dir: str | Path,
    *,
    voltage_data_filename: str = "voltage_injection_ac.dat",
    current_data_filename: str = "current_injection_ac.dat",
    voltage_vector_names: tuple[str, str] = ("i_vi1", "v_x1"),
    current_vector_names: tuple[str, str] = ("i_vi2", "v_x2"),
) -> dict[str, Any]:
    """Run and combine caller-authored Tian voltage/current injection decks.

    Each deck must perform an AC analysis and write one wrdata table in its
    own working directory. The table layout must be frequency followed by
    real/imaginary pairs for the two named vectors. The voltage-injection
    deck supplies I(Vi1), V(X1); the current-injection deck supplies
    I(Vi2), V(X2). The two frequency grids must match.

    This orchestration helper does not generate or validate injection
    topology, DC-bias preservation, loop isolation, probe placement, or
    source directions. Those are properties of the caller-authored decks
    and must be validated against a known reference circuit before use on
    a real amplifier.
    """
    import json
    from .spice import run_ngspice

    def validate_filename(value: str, name: str) -> str:
        if not isinstance(value, str) or not value or Path(value).name != value:
            raise ValueError(f"{name} must be a non-empty filename without directory components.")
        return value

    voltage_data_filename = validate_filename(voltage_data_filename, "voltage_data_filename")
    current_data_filename = validate_filename(current_data_filename, "current_data_filename")
    if len(voltage_vector_names) != 2 or len(current_vector_names) != 2:
        raise ValueError("Each Tian injection table must name exactly two vectors.")
    all_vector_names = tuple(voltage_vector_names) + tuple(current_vector_names)
    if any(not isinstance(name, str) or not name.strip() for name in all_vector_names):
        raise ValueError("Tian vector names must be non-empty strings.")
    if len(set(voltage_vector_names)) != 2 or len(set(current_vector_names)) != 2:
        raise ValueError("Vector names within each injection table must be unique.")

    voltage_deck = Path(voltage_injection_deck_path).expanduser().resolve()
    current_deck = Path(current_injection_deck_path).expanduser().resolve()
    if not voltage_deck.is_file():
        raise FileNotFoundError(f"Voltage-injection SPICE deck does not exist: {voltage_deck}")
    if not current_deck.is_file():
        raise FileNotFoundError(f"Current-injection SPICE deck does not exist: {current_deck}")
    input_decks = {
        "voltage_injection": {
            "path": str(voltage_deck),
            "size_bytes": voltage_deck.stat().st_size,
            "sha256": hashlib.sha256(voltage_deck.read_bytes()).hexdigest(),
        },
        "current_injection": {
            "path": str(current_deck),
            "size_bytes": current_deck.stat().st_size,
            "sha256": hashlib.sha256(current_deck.read_bytes()).hexdigest(),
        },
    }

    destination = Path(output_dir).expanduser().resolve()
    voltage_dir = destination / "voltage_injection"
    current_dir = destination / "current_injection"
    voltage_dir.mkdir(parents=True, exist_ok=True)
    current_dir.mkdir(parents=True, exist_ok=True)

    voltage_run = run_ngspice(voltage_deck, voltage_dir)
    current_run = run_ngspice(current_deck, current_dir)
    if voltage_run.get("exit_code") != 0 or current_run.get("exit_code") != 0:
        raise RuntimeError("Both Tian injection ngspice runs must complete successfully.")

    voltage_data = parse_ngspice_complex_ac_wrdata(
        voltage_dir / voltage_data_filename,
        vector_names=voltage_vector_names,
    )
    current_data = parse_ngspice_complex_ac_wrdata(
        current_dir / current_data_filename,
        vector_names=current_vector_names,
    )
    frequency = np.asarray(voltage_data["frequency_hz"], dtype=np.float64)
    current_frequency = np.asarray(current_data["frequency_hz"], dtype=np.float64)
    if frequency.shape != current_frequency.shape or not np.allclose(
        frequency, current_frequency, rtol=1e-10, atol=0.0
    ):
        raise ValueError("Tian voltage- and current-injection AC frequency grids must match.")

    voltage_current = np.asarray(
        voltage_data["phasors"][voltage_vector_names[0]], dtype=np.complex128
    )
    voltage_probe = np.asarray(
        voltage_data["phasors"][voltage_vector_names[1]], dtype=np.complex128
    )
    current_current = np.asarray(
        current_data["phasors"][current_vector_names[0]], dtype=np.complex128
    )
    current_probe = np.asarray(
        current_data["phasors"][current_vector_names[1]], dtype=np.complex128
    )
    return_ratio = tian_return_ratio_from_measurements(
        frequency,
        voltage_current,
        voltage_probe,
        current_current,
        current_probe,
    )
    summary = summarize_loop_gain_response(frequency, return_ratio)
    report = {
        "schema": "n2s.tian-dual-injection-analysis/v1",
        "voltage_injection_run": voltage_run,
        "current_injection_run": current_run,
        "input_decks": input_decks,
        "frequency_hz": frequency.tolist(),
        "return_ratio_real": return_ratio.real.tolist(),
        "return_ratio_imag": return_ratio.imag.tolist(),
        "return_ratio_magnitude": np.abs(return_ratio).tolist(),
        "return_ratio_phase_deg": (np.unwrap(np.angle(return_ratio)) * 180.0 / math.pi).tolist(),
        "loop_gain_summary": summary,
        "measurement_mapping": {
            "A": "-I(Vi2) from current-injection run",
            "B": "-I(Vi1) from voltage-injection run",
            "C": "V(X2) from current-injection run",
            "D": "V(X1) from voltage-injection run",
        },
        "measurement_files": {
            "voltage_injection": {
                "filename": voltage_data_filename,
                "vectors": list(voltage_vector_names),
            },
            "current_injection": {
                "filename": current_data_filename,
                "vectors": list(current_vector_names),
            },
        },
        "measurement_scope": (
            "paired simulation orchestration and Tian algebra only; caller must validate "
            "the injection topology, DC operating point, source directions, probe identity, "
            "single-loop isolation, model validity and sweep range"
        ),
    }
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "tian_loop_gain_report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def tian_return_ratio_from_measurements(
    frequency_hz: np.ndarray,
    voltage_injection_current_a: np.ndarray,
    voltage_injection_voltage_v: np.ndarray,
    current_injection_current_a: np.ndarray,
    current_injection_voltage_v: np.ndarray,
) -> np.ndarray:
    """Recover Tian's true return ratio from the two AC injection runs.

    The arguments are complex AC phasors from two otherwise-identical,
    DC-biased copies of the same single-loop circuit:
      A = -I(Vi2), B = -I(Vi1), C = V(X2), D = V(X1)
    using the source directions and probe-node convention in the N2S
    Tian testbench.  The returned ratio is
      T = (2*(A*D - B*C) - A + D) /
          (2*(B*C - A*D) + A - D + 1).

    This function only combines measured phasors. It does not create the
    injection testbench, prove that the chosen point isolates one loop, or
    validate simulator sign conventions. Validate those independently.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    current_v = np.asarray(voltage_injection_current_a, dtype=np.complex128).reshape(-1)
    voltage_v = np.asarray(voltage_injection_voltage_v, dtype=np.complex128).reshape(-1)
    current_i = np.asarray(current_injection_current_a, dtype=np.complex128).reshape(-1)
    voltage_i = np.asarray(current_injection_voltage_v, dtype=np.complex128).reshape(-1)
    arrays = (current_v, voltage_v, current_i, voltage_i)
    if frequency.size == 0 or any(values.size != frequency.size for values in arrays):
        raise ValueError("Tian measurements require non-empty matching frequency and phasor arrays.")
    if not np.all(np.isfinite(frequency)) or np.any(frequency <= 0) or np.any(np.diff(frequency) <= 0):
        raise ValueError("Tian frequencies must be finite, positive and strictly increasing.")
    if any(not np.all(np.isfinite(values.real)) or not np.all(np.isfinite(values.imag)) for values in arrays):
        raise ValueError("Tian injection phasors must be finite.")
    # Map the explicit source-current/node-voltage measurements to Tian A-D.
    a = -current_i
    b = -current_v
    c = voltage_i
    d = voltage_v
    numerator = 2.0 * (a * d - b * c) - a + d
    denominator = 2.0 * (b * c - a * d) + a - d + 1.0
    scale = np.maximum.reduce((
        np.ones(frequency.size),
        np.abs(2.0 * (b * c - a * d)),
        np.abs(a), np.abs(d),
    ))
    singular = np.abs(denominator) <= 32.0 * np.finfo(np.float64).eps * scale
    if np.any(singular):
        raise ValueError("Tian measurement combination is singular at one or more frequencies.")
    result = numerator / denominator
    if not np.all(np.isfinite(result.real)) or not np.all(np.isfinite(result.imag)):
        raise ValueError("Tian return-ratio calculation produced non-finite values.")
    return result


def calculate_normalized_determinant_function(
    frequency_hz: np.ndarray,
    sequential_return_ratios: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Combine sequentially extracted multi-loop return ratios into an NDF.

    The mapping must be supplied in the exact loop-elimination order used by
    the circuit analysis. Each R_i must be measured after the previously
    listed active loop sources have been neutralized, with all remaining
    active loops and the intended terminations retained. Then
        NDF = product_i (1 + R_i)
        RR_total = NDF - 1

    This is algebraic post-processing only. It does not generate or validate
    the sequential unilateralization/injection experiments, and stability
    interpretation additionally requires a stable all-loops-nulled base
    network and correct Nyquist encirclement accounting.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    if frequency.size < 2 or not np.all(np.isfinite(frequency)):
        raise ValueError("Multi-loop analysis requires at least two finite frequency samples.")
    if np.any(frequency <= 0.0) or np.any(np.diff(frequency) <= 0.0):
        raise ValueError("Multi-loop frequencies must be positive and strictly increasing.")
    if not isinstance(sequential_return_ratios, dict) or not sequential_return_ratios:
        raise ValueError("sequential_return_ratios must be a non-empty ordered mapping.")
    ndf = np.ones(frequency.size, dtype=np.complex128)
    measurements: list[dict[str, Any]] = []
    for name, values in sequential_return_ratios.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Every sequential loop must have a non-empty name.")
        ratio = np.asarray(values, dtype=np.complex128).reshape(-1)
        if ratio.size != frequency.size:
            raise ValueError(f"Return-ratio samples for {name} must match the frequency grid.")
        if not np.all(np.isfinite(ratio.real)) or not np.all(np.isfinite(ratio.imag)):
            raise ValueError(f"Return-ratio samples for {name} must be finite.")
        ndf *= 1.0 + ratio
        measurements.append({
            "name": name,
            "return_ratio_real": ratio.real.tolist(),
            "return_ratio_imag": ratio.imag.tolist(),
        })
    total = ndf - 1.0
    if not np.all(np.isfinite(ndf.real)) or not np.all(np.isfinite(ndf.imag)):
        raise ValueError("Normalized determinant calculation produced non-finite values.")
    return {
        "schema": "n2s.normalized-determinant-function/v1",
        "frequency_hz": frequency.tolist(),
        "loop_elimination_order": [item["name"] for item in measurements],
        "sequential_return_ratios": measurements,
        "normalized_determinant_real": ndf.real.tolist(),
        "normalized_determinant_imag": ndf.imag.tolist(),
        "total_return_ratio_real": total.real.tolist(),
        "total_return_ratio_imag": total.imag.tolist(),
        "formula": "NDF = product_i(1 + RR_i); total_return_ratio = NDF - 1",
        "measurement_scope": (
            "ordered sequential-return-ratio algebra only; each RR_i must be "
            "measured after earlier loops are neutralized; no injection topology "
            "or stable passive-base condition is verified here"
        ),
        "simulation_performed": False,
    }



def count_nyquist_encirclements(
    contour: np.ndarray,
    *,
    origin_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Count the winding of an explicitly closed complex contour around zero.

    The caller must supply the complete, correctly oriented Nyquist contour,
    including its closure. This geometric helper does not construct the
    negative-frequency branch, infer endpoint closures, check open-loop RHP
    poles, or determine closed-loop stability.
    """
    points = np.asarray(contour, dtype=np.complex128).reshape(-1)
    if points.size < 4:
        raise ValueError("Nyquist contour requires at least four complex samples.")
    if not np.all(np.isfinite(points.real)) or not np.all(np.isfinite(points.imag)):
        raise ValueError("Nyquist contour samples must be finite.")
    if not math.isfinite(float(origin_tolerance)) or origin_tolerance <= 0:
        raise ValueError("origin_tolerance must be finite and positive.")
    if abs(points[0] - points[-1]) > origin_tolerance:
        raise ValueError("Nyquist contour must be explicitly closed (first and last samples must match).")
    if np.any(np.abs(points) <= origin_tolerance):
        raise ValueError("Nyquist contour touches or approaches the origin within origin_tolerance.")

    # Reject line segments that pass through the origin even when neither
    # endpoint sample is itself close to zero.
    starts = points[:-1]
    deltas = points[1:] - starts
    lengths_squared = np.abs(deltas) ** 2
    projection = np.zeros_like(lengths_squared, dtype=np.float64)
    nonzero = lengths_squared > 0.0
    projection[nonzero] = -np.real(np.conjugate(starts[nonzero]) * deltas[nonzero]) / lengths_squared[nonzero]
    projection = np.clip(projection, 0.0, 1.0)
    closest = starts + projection * deltas
    if np.any(np.abs(closest) <= origin_tolerance):
        raise ValueError("A Nyquist contour segment touches or approaches the origin within origin_tolerance.")

    phase_steps = np.angle(points[1:] * np.conjugate(points[:-1]))
    winding = float(np.sum(phase_steps) / (2.0 * math.pi))
    integer_winding = int(round(winding))
    if abs(winding - integer_winding) > 1e-6:
        raise ValueError("Closed-contour winding is numerically ambiguous; increase contour precision.")
    return {
        "schema": "n2s.nyquist-encirclement-count/v1",
        "winding_number_ccw_positive": integer_winding,
        "counterclockwise_encirclements": max(integer_winding, 0),
        "clockwise_encirclements": max(-integer_winding, 0),
        "sample_count": int(points.size),
        "maximum_phase_step_deg": float(np.max(np.abs(phase_steps)) * 180.0 / math.pi),
        "origin_tolerance": float(origin_tolerance),
        "measurement_scope": (
            "geometric winding count for the caller-supplied explicitly closed contour only; "
            "does not construct a Nyquist contour, count open-loop right-half-plane poles, "
            "or establish closed-loop stability"
        ),
    }



def analyze_nyquist_stability(
    determinant_contour: np.ndarray,
    *,
    open_loop_rhp_pole_count: int,
    contour_complete: bool,
    origin_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """Count argument-principle zeros without asserting physical stability.

    The completeness flag is caller-attested metadata only. It is not
    independent evidence that the contour, pole count, loop matrix, or
    underlying circuit model is valid.
    """
    if type(open_loop_rhp_pole_count) is not int or open_loop_rhp_pole_count < 0:
        raise ValueError("open_loop_rhp_pole_count must be a non-negative integer.")
    if type(contour_complete) is not bool:
        raise ValueError("contour_complete must be an explicit boolean attestation.")
    winding = count_nyquist_encirclements(
        determinant_contour, origin_tolerance=origin_tolerance
    )
    closed_loop_rhp_zero_count = (
        open_loop_rhp_pole_count - winding["winding_number_ccw_positive"]
    )
    if closed_loop_rhp_zero_count < 0:
        raise ValueError(
            "Nyquist winding and open-loop RHP pole count are inconsistent "
            "with the supplied RHP contour orientation."
        )
    return {
        "schema": "n2s.nyquist-stability-accounting/v1",
        "contour_complete_attested": contour_complete,
        "open_loop_rhp_pole_count": open_loop_rhp_pole_count,
        "winding_number_ccw_positive": winding["winding_number_ccw_positive"],
        "closed_loop_rhp_zero_count": closed_loop_rhp_zero_count,
        "classification": "not_classified_unvalidated_evidence",
        "stability_conclusion_provided": False,
        "nyquist_count": winding,
        "interpretation": (
            "Argument-principle count for caller-supplied determinant samples "
            "only. Completeness is self-attested and not independently checked. "
            "The helper does not validate the physical loop-gain matrix, "
            "contour sampling/closure, open-loop pole count, all-loops-nulled "
            "base circuit, or any vendor-TIA measurement."
        ),
    }


def summarize_loop_gain_response(
    frequency_hz: np.ndarray,
    return_ratio: np.ndarray,
) -> dict[str, Any]:
    """Summarize measured open-loop return-ratio data.

    The caller must obtain return_ratio using a validated loop-injection
    method that preserves the circuit's DC bias and loading. This function
    does not generate an injection circuit and does not infer loop gain from
    the closed-loop TIA transfer function.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    ratio = np.asarray(return_ratio, dtype=np.complex128).reshape(-1)
    if frequency.size < 3 or ratio.size != frequency.size:
        raise ValueError("Loop-gain data requires at least three matching frequency and return-ratio samples.")
    if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(ratio.real)) or not np.all(np.isfinite(ratio.imag)):
        raise ValueError("Loop-gain samples must be finite.")
    if np.any(frequency <= 0) or np.any(np.diff(frequency) <= 0):
        raise ValueError("Loop-gain frequencies must be positive and strictly increasing.")
    magnitude = np.abs(ratio)
    if np.any(magnitude <= 0):
        raise ValueError("Loop-gain magnitudes must be non-zero to calculate margins.")

    magnitude_db = 20.0 * np.log10(magnitude)
    phase_deg = np.unwrap(np.angle(ratio)) * (180.0 / math.pi)
    log_frequency = np.log10(frequency)

    def crossing(index: int, crossing_values: np.ndarray, target: float,
                 reported_values: np.ndarray) -> tuple[float, float]:
        """Interpolate the crossing axis and reported value at that point."""
        y0 = float(crossing_values[index])
        y1 = float(crossing_values[index + 1])
        fraction = (target - y0) / (y1 - y0)
        log_f = log_frequency[index] + fraction * (log_frequency[index + 1] - log_frequency[index])
        reported = float(reported_values[index] + fraction * (reported_values[index + 1] - reported_values[index]))
        return float(10.0 ** log_f), reported

    def unique_crossings(items: list[dict[str, float]]) -> list[dict[str, float]]:
        """Collapse a sample-exact crossing also seen by an adjacent interval."""
        items.sort(key=lambda item: item["frequency_hz"])
        unique: list[dict[str, float]] = []
        for item in items:
            if unique and math.isclose(item["frequency_hz"], unique[-1]["frequency_hz"], rel_tol=1e-12, abs_tol=0.0):
                continue
            unique.append(item)
        return unique

    gain_crossovers: list[dict[str, float]] = []
    for index, value in enumerate(magnitude_db):
        if value == 0.0:
            phase = float(phase_deg[index])
            gain_crossovers.append({
                "frequency_hz": float(frequency[index]),
                "phase_deg": phase,
                "phase_margin_deg": 180.0 + phase,
            })
    for index in range(frequency.size - 1):
        y0, y1 = float(magnitude_db[index]), float(magnitude_db[index + 1])
        if y0 * y1 < 0.0:
            f_cross, phase = crossing(index, magnitude_db, 0.0, phase_deg)
            gain_crossovers.append({
                "frequency_hz": f_cross,
                "phase_deg": phase,
                "phase_margin_deg": 180.0 + phase,
            })
    gain_crossovers = unique_crossings(gain_crossovers)

    phase_crossovers: list[dict[str, float]] = []
    low_phase = math.floor((float(np.min(phase_deg)) + 180.0) / 360.0) - 1
    high_phase = math.ceil((float(np.max(phase_deg)) + 180.0) / 360.0) + 1
    targets = [-180.0 + 360.0 * k for k in range(low_phase, high_phase + 1)]
    for target in targets:
        for index, value in enumerate(phase_deg):
            if float(value) == target:
                gain_db = float(magnitude_db[index])
                phase_crossovers.append({
                    "frequency_hz": float(frequency[index]),
                    "phase_deg": float(target),
                    "gain_db": gain_db,
                    "gain_margin_db": -gain_db,
                    "gain_margin_ratio": float(10.0 ** (-gain_db / 20.0)),
                })
        for index in range(frequency.size - 1):
            p0, p1 = float(phase_deg[index]), float(phase_deg[index + 1])
            if (p0 - target) * (p1 - target) < 0.0:
                f_cross, gain_db = crossing(index, phase_deg, target, magnitude_db)
                phase_crossovers.append({
                    "frequency_hz": f_cross,
                    "phase_deg": float(target),
                    "gain_db": gain_db,
                    "gain_margin_db": -gain_db,
                    "gain_margin_ratio": float(10.0 ** (-gain_db / 20.0)),
                })
    phase_crossovers = unique_crossings(phase_crossovers)

    phase_margins = [item["phase_margin_deg"] for item in gain_crossovers]
    gain_margins = [item["gain_margin_db"] for item in phase_crossovers]
    return {
        "schema": "n2s.loop-gain-margin-summary/v1",
        "gain_crossovers": gain_crossovers,
        "phase_crossovers": phase_crossovers,
        "worst_phase_margin_deg": min(phase_margins) if phase_margins else None,
        "worst_gain_margin_db": min(gain_margins) if gain_margins else None,
        "gain_crossover_in_measured_range": bool(gain_crossovers),
        "phase_crossover_in_measured_range": bool(phase_crossovers),
        "sample_count": int(frequency.size),
        "measurement_scope": (
            "post-processing of caller-supplied open-loop return-ratio data only; "
            "validity depends on the external injection method, circuit topology, "
            "bias preservation, loading, and adequate sweep range"
        ),
        "limitations": [
            "This function does not perform or validate Middlebrook/Tian loop injection.",
            "A missing crossover in the sampled range is not proof of infinite margin.",
            "Multiple crossovers are reported; stability interpretation requires the full Nyquist context and topology.",
            "The result is not a stability signoff or substitute for validation against known circuits.",
        ],
    }



def _audit_sequential_tian_deck_pair(
    voltage_deck_path: str | Path,
    current_deck_path: str | Path,
    *,
    loop_name: str,
    voltage_source_ref: str,
    current_source_ref: str,
    neutralized_source_refs: list[str],
) -> dict[str, Any]:
    """Audit the declared source inventory and excitation states in paired decks.

    The voltage deck excites only its declared voltage injection source. The
    current deck excites only its declared current injection source. Every
    other injection source is AC-nulled. The neutralized list contains explicit
    source references (normally V_INJ_* references) and is audited as such;
    no current-source names are inferred from it. This is a declaration audit,
    not proof of feedback topology or physical loop-break placement.
    """
    paths = {
        "voltage": Path(voltage_deck_path).expanduser().resolve(),
        "current": Path(current_deck_path).expanduser().resolve(),
    }
    for mode, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{mode} injection deck for loop {loop_name} is missing: {path}")

    def read_deck(path: Path) -> tuple[list[str], dict[str, tuple[str, ...]]]:
        normalized: list[str] = []
        sources: dict[str, tuple[str, ...]] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith(("*", ";")):
                continue
            tokens = line.split()
            ref = tokens[0].upper()
            if ref.startswith(("V_INJ_", "I_INJ_")):
                if ref in sources:
                    raise ValueError(f"Duplicate injection source {ref} in {path}.")
                if len(tokens) != 7 or tokens[3].upper() != "DC" or tokens[5].upper() != "AC":
                    raise ValueError(f"Injection source {ref} has an invalid DC/AC declaration.")
                sources[ref] = (
                    ref, tokens[1].casefold(), tokens[2].casefold(),
                    "DC", tokens[4].casefold(), "AC", tokens[6].casefold(),
                )
            else:
                normalized.append(" ".join(tokens).casefold())
        return normalized, sources

    voltage_lines, voltage_sources = read_deck(paths["voltage"])
    current_lines, current_sources = read_deck(paths["current"])
    if voltage_lines != current_lines:
        raise ValueError(f"Loop {loop_name} paired decks differ outside injection source declarations.")
    if set(voltage_sources) != set(current_sources):
        raise ValueError(f"Loop {loop_name} voltage/current decks have different injection source inventories.")
    # Paired Tian runs must retain identical injection terminals and polarity.
    for source_ref in sorted(voltage_sources):
        if voltage_sources[source_ref][1:3] != current_sources[source_ref][1:3]:
            raise ValueError(
                f"Loop {loop_name} injection source {source_ref} has different terminal nodes or polarity in the voltage/current decks."
            )

    vref = voltage_source_ref.upper()
    iref = current_source_ref.upper()
    neutralized = [item.upper() for item in neutralized_source_refs]
    if vref not in voltage_sources or iref not in current_sources:
        raise ValueError(f"Loop {loop_name} target voltage/current injection source is missing.")
    if not vref.startswith("V_INJ_") or not iref.startswith("I_INJ_"):
        raise ValueError(f"Loop {loop_name} target source references must identify voltage and current sources.")
    if vref.removeprefix("V_INJ_") != iref.removeprefix("I_INJ_"):
        raise ValueError(f"Loop {loop_name} target voltage/current injection sources must form one named loop pair.")

    all_voltage_refs = {ref for ref in voltage_sources if ref.startswith("V_INJ_")}
    all_current_refs = {ref for ref in current_sources if ref.startswith("I_INJ_")}
    if vref in neutralized or iref in neutralized:
        raise ValueError(f"Loop {loop_name} target source cannot also be neutralized.")
    if len(neutralized) != len(set(neutralized)):
        raise ValueError(f"Loop {loop_name} neutralized source references must be unique.")
    unknown_neutralized = set(neutralized).difference(all_voltage_refs | all_current_refs)
    if unknown_neutralized:
        raise ValueError(
            f"Loop {loop_name} neutralized source inventory contains unknown references: "
            f"{', '.join(sorted(unknown_neutralized))}."
        )

    def is_state(declaration: tuple[str, ...], dc: float, ac: float) -> bool:
        try:
            return (
                declaration[3] == "DC"
                and float(declaration[4]) == dc
                and declaration[5] == "AC"
                and float(declaration[6]) == ac
            )
        except (TypeError, ValueError):
            return False

    # All active loop sources other than the selected source are AC-nulled.
    for ref in all_voltage_refs:
        expected_ac = 1.0 if ref == vref else 0.0
        if not is_state(voltage_sources[ref], 0.0, expected_ac):
            role = "Target" if ref == vref else ("Previously neutralized" if ref in neutralized else "Non-target")
            raise ValueError(f"{role} voltage source {ref} is not AC-nulled; it must be DC 0 AC {int(expected_ac)}.")
    for ref in all_current_refs:
        if not is_state(voltage_sources[ref], 0.0, 0.0):
            raise ValueError(f"Non-target current source {ref} must be DC 0 AC 0 in the voltage-injection deck.")

    for ref in all_voltage_refs:
        if not is_state(current_sources[ref], 0.0, 0.0):
            role = "Previously neutralized" if ref in neutralized else "Non-target"
            raise ValueError(f"{role} voltage source {ref} is not AC-nulled; it must be DC 0 AC 0.")
    for ref in all_current_refs:
        expected_ac = 1.0 if ref == iref else 0.0
        if not is_state(current_sources[ref], 0.0, expected_ac):
            role = "Target" if ref == iref else ("Previously neutralized" if ref in neutralized else "Non-target")
            raise ValueError(f"{role} current source {ref} must be DC 0 AC {int(expected_ac)}.")

    return {
        "loop_name": loop_name,
        "source_inventory": sorted(voltage_sources),
        "target_voltage_source": vref,
        "target_current_source": iref,
        "neutralized_source_refs": neutralized,
        "deck_pair_inventory_matches": True,
        "deck_non_source_structure_matches": True,
        "source_declarations_checked": True,
        "scope": "source declaration and paired deck structural audit only; not feedback topology proof",
    }

def run_sequential_multi_loop_tian_analysis(
    loop_experiments: list[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Execute ordered paired Tian runs and compose their multi-loop NDF.

    Each experiment must contain:
      - loop_name: unique non-empty identifier;
      - voltage_injection_deck_path and current_injection_deck_path;
      - neutralized_loops: exact ordered names of all earlier loops;
      - voltage_source_ref: target V_INJ_* source reference;
      - neutralized_source_refs: source references that must be AC-nulled.

    Deck text is audited for injection source inventory and DC/AC declarations
    before simulation. This remains a source declaration check, not a complete
    topology or feedback-termination proof.

    The explicit sequence metadata prevents accidentally treating independent
    loop measurements as a sequential NDF decomposition. It is still caller-
    asserted metadata: this function cannot inspect a deck's topology to prove
    that earlier loop sources were actually neutralized, that remaining loops
    stayed active, or that the all-loops-nulled base network is stable.
    """
    import json

    if not isinstance(loop_experiments, list) or not loop_experiments:
        raise ValueError("loop_experiments must be a non-empty ordered list.")

    required = {
        "loop_name",
        "voltage_injection_deck_path",
        "current_injection_deck_path",
        "neutralized_loops",
    }
    names: list[str] = []
    source_audits: list[dict[str, Any] | None] = []
    # Source inventory is a sequence-wide contract: every loop must contribute
    # one unique voltage/current pair, and its neutralization list must be the
    # exact ordered concatenation of every preceding pair.
    declared_source_refs: list[str] = []
    declared_source_ref_set: set[str] = set()
    for index, experiment in enumerate(loop_experiments):
        if not isinstance(experiment, dict):
            raise ValueError(f"Loop experiment {index} must be a mapping.")
        missing = required.difference(experiment)
        if missing:
            raise ValueError(
                f"Loop experiment {index} is missing required fields: {', '.join(sorted(missing))}."
            )
        name = experiment["loop_name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Loop experiment {index} loop_name must be non-empty.")
        if name in names:
            raise ValueError(f"Duplicate sequential loop name: {name}.")
        neutralized = experiment["neutralized_loops"]
        if not isinstance(neutralized, list) or neutralized != names:
            raise ValueError(
                f"Loop {name} must declare neutralized_loops exactly as the preceding order: {names}."
            )
        source_audit = None
        has_source_contract = any(
            field in experiment
            for field in (
                "voltage_source_ref", "current_source_ref",
                "source_refs", "neutralized_source_refs",
            )
        )
        if has_source_contract:
            required_source_fields = {
                "voltage_source_ref", "current_source_ref",
                "source_refs", "neutralized_source_refs",
            }
            missing_source_fields = required_source_fields.difference(experiment)
            if missing_source_fields:
                raise ValueError(
                    f"Loop {name} is missing source-audit fields: "
                    f"{', '.join(sorted(missing_source_fields))}."
                )
            source_refs = experiment["source_refs"]
            if (
                not isinstance(source_refs, list) or len(source_refs) != 2
                or any(not isinstance(item, str) or not item.strip() for item in source_refs)
                or len({item.casefold() for item in source_refs}) != 2
            ):
                raise ValueError(f"Loop {name} source_refs must contain its distinct voltage/current source references.")
            current_refs = [item.casefold() for item in source_refs]
            collisions = declared_source_ref_set.intersection(current_refs)
            if collisions:
                raise ValueError(
                    f"Loop {name} source_refs reuse earlier injection source references: "
                    f"{sorted(collisions)}."
                )
            neutralized_refs = experiment["neutralized_source_refs"]
            if (
                not isinstance(neutralized_refs, list)
                or any(
                    not isinstance(item, str)
                    or not item.strip()
                    or item != item.upper()
                    for item in neutralized_refs
                )
                or neutralized_refs != declared_source_refs
            ):
                raise ValueError(
                    f"Loop {name} neutralized_source_refs do not match the preceding loop source references."
                )
            source_audit = _audit_sequential_tian_deck_pair(
                experiment["voltage_injection_deck_path"],
                experiment["current_injection_deck_path"],
                loop_name=name,
                voltage_source_ref=experiment["voltage_source_ref"],
                current_source_ref=experiment["current_source_ref"],
                neutralized_source_refs=experiment["neutralized_source_refs"],
            )
            if [experiment["voltage_source_ref"], experiment["current_source_ref"]] != source_refs:
                raise ValueError(f"Loop {name} source_refs must exactly match voltage/current source references.")
            declared_source_refs.extend(source_refs)
            declared_source_ref_set.update(current_refs)
        source_audits.append(source_audit)
        names.append(name)

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    frequency: np.ndarray | None = None
    ratios: dict[str, np.ndarray] = {}
    loop_reports: list[dict[str, Any]] = []

    for index, experiment in enumerate(loop_experiments, start=1):
        name = experiment["loop_name"]
        result = run_tian_dual_injection_analysis(
            experiment["voltage_injection_deck_path"],
            experiment["current_injection_deck_path"],
            destination / f"loop_{index:03d}",
            voltage_data_filename=experiment.get(
                "voltage_data_filename", "voltage_injection_ac.dat"
            ),
            current_data_filename=experiment.get(
                "current_data_filename", "current_injection_ac.dat"
            ),
            voltage_vector_names=tuple(
                experiment.get("voltage_vector_names", ("i_vi1", "v_x1"))
            ),
            current_vector_names=tuple(
                experiment.get("current_vector_names", ("i_vi2", "v_x2"))
            ),
        )
        measured_frequency = np.asarray(result.get("frequency_hz", []), dtype=np.float64)
        real = np.asarray(result.get("return_ratio_real", []), dtype=np.float64)
        imag = np.asarray(result.get("return_ratio_imag", []), dtype=np.float64)
        if (
            measured_frequency.size < 2
            or real.shape != measured_frequency.shape
            or imag.shape != measured_frequency.shape
            or not np.all(np.isfinite(measured_frequency))
            or not np.all(np.isfinite(real))
            or not np.all(np.isfinite(imag))
        ):
            raise ValueError(f"Loop {name} returned malformed frequency or return-ratio samples.")
        if frequency is None:
            frequency = measured_frequency
        elif frequency.shape != measured_frequency.shape or not np.allclose(
            frequency, measured_frequency, rtol=1e-10, atol=0.0
        ):
            raise ValueError(
                f"Sequential loop {name} frequency grid does not match the preceding measurements."
            )
        ratios[name] = real + 1j * imag
        loop_reports.append({
            "loop_name": name,
            "neutralized_loops_before_measurement": list(experiment["neutralized_loops"]),
            "experiment_metadata_is_caller_asserted": True,
            "source_deck_audit": source_audits[index - 1] or {
                "source_declarations_checked": False,
                "scope": "planning_only; no deck-level source contract was supplied",
            },
            "analysis": result,
        })

    assert frequency is not None
    ndf = calculate_normalized_determinant_function(frequency, ratios)
    report = {
        "schema": "n2s.sequential-multi-loop-tian-analysis/v1",
        "loop_elimination_order": names,
        "loop_experiments": loop_reports,
        "normalized_determinant_analysis": ndf,
        "all_loops_nulled_base_stability": "not_verified",
        "topology_and_neutralization": (
            "deck-level source declarations audited only when source metadata is supplied; "
            "legacy metadata-only inputs remain planning_only"
        ),
        "simulation_performed": True,
        "measurement_scope": (
            "ordered paired Tian ngspice simulations and NDF algebra; this helper "
            "does not prove loop unilateralization, preservation of remaining-loop "
            "terminations, a stable all-loops-nulled base, complete Nyquist contour "
            "coverage, or closed-loop stability"
        ),
    }
    report_path = destination / "sequential_multi_loop_tian_report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report



def decompose_multi_loop_return_ratio_matrix(
    frequency_hz: np.ndarray,
    return_ratio_matrix: np.ndarray,
    *,
    loop_names: tuple[str, ...] | None = None,
    elimination_order: tuple[str, ...] | None = None,
    pivot_tolerance: float = 32.0 * np.finfo(np.float64).eps,
) -> dict[str, Any]:
    """Schur-decompose an N×N return-ratio matrix into sequential loops.

    For the convention that the closed-loop return difference is det(I + L),
    eliminating loop i partitions the current matrix as

        L = [[a, b], [c, D]]
        RR_i = a
        L_reduced = D - c b / (1 + a).

    Repeating this operation in the declared loop order yields
    product_i(1 + RR_i) == det(I + L). This is an analytical operation on a
    caller-supplied return-ratio matrix. It does not extract L from SPICE,
    validate physical loop breaks, or prove stability of an all-loops-nulled
    base circuit.
    """
    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    matrix = np.asarray(return_ratio_matrix, dtype=np.complex128)
    if frequency.size < 2 or not np.all(np.isfinite(frequency)):
        raise ValueError("Coupled-loop analysis requires at least two finite frequency samples.")
    if np.any(frequency <= 0.0) or np.any(np.diff(frequency) <= 0.0):
        raise ValueError("Coupled-loop frequencies must be positive and strictly increasing.")
    if (
        matrix.ndim != 3
        or matrix.shape[0] != frequency.size
        or matrix.shape[1] != matrix.shape[2]
        or matrix.shape[1] < 2
    ):
        raise ValueError(
            "return_ratio_matrix must have shape (frequency_samples, loop_count, loop_count) "
            "with loop_count at least two."
        )
    if not np.all(np.isfinite(matrix.real)) or not np.all(np.isfinite(matrix.imag)):
        raise ValueError("Return-ratio matrix samples must be finite.")
    loop_count = matrix.shape[1]
    if loop_names is None:
        names = tuple(f"loop_{index + 1}" for index in range(loop_count))
    else:
        names = loop_names
    if (
        not isinstance(names, tuple)
        or len(names) != loop_count
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("loop_names must contain one distinct non-empty name per matrix loop.")
    order = names if elimination_order is None else elimination_order
    if (
        not isinstance(order, tuple)
        or len(order) != loop_count
        or len(set(order)) != loop_count
        or set(order) != set(names)
    ):
        raise ValueError("elimination_order must be a permutation of loop_names.")
    tolerance = float(pivot_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("pivot_tolerance must be finite and positive.")

    indices = [names.index(name) for name in order]
    reduced = matrix[:, indices, :][:, :, indices].copy()
    sequential: dict[str, np.ndarray] = {}
    minimum_pivot_magnitude = math.inf
    for index, name in enumerate(order):
        pivot = 1.0 + reduced[:, 0, 0]
        scale = np.maximum(1.0, np.abs(reduced[:, 0, 0]))
        singular = np.abs(pivot) <= tolerance * scale
        if np.any(singular):
            bad_frequency = float(frequency[int(np.flatnonzero(singular)[0])])
            if index == 0:
                raise ValueError(
                    f"Sequential matrix decomposition has a singular first-loop pivot "
                    f"for {name} at {bad_frequency:.12g} Hz."
                )
            raise ValueError(
                f"Sequential matrix decomposition has a singular loop pivot for {name} "
                f"at {bad_frequency:.12g} Hz."
            )
        minimum_pivot_magnitude = min(
            minimum_pivot_magnitude, float(np.min(np.abs(pivot)))
        )
        sequential[name] = reduced[:, 0, 0].copy()
        if reduced.shape[1] > 1:
            column = reduced[:, 1:, 0].copy()
            row = reduced[:, 0, 1:].copy()
            schur = reduced[:, 1:, 1:].copy()
            reduced = schur - (
                column[:, :, None] * row[:, None, :] / pivot[:, None, None]
            )

    ndf = calculate_normalized_determinant_function(frequency, sequential)
    determinant = np.linalg.det(
        np.eye(loop_count, dtype=np.complex128)[None, :, :] + matrix
    )
    ndf_values = (
        np.asarray(ndf["normalized_determinant_real"], dtype=np.float64)
        + 1j * np.asarray(ndf["normalized_determinant_imag"], dtype=np.float64)
    )
    residual = ndf_values - determinant
    if not np.all(np.isfinite(determinant.real)) or not np.all(np.isfinite(determinant.imag)):
        raise ValueError("Coupled return-difference determinant produced non-finite values.")
    return {
        "schema": "n2s.multi-loop-return-ratio-matrix-decomposition/v1",
        "loop_names": list(names),
        "loop_elimination_order": list(order),
        "sequential_return_ratios": ndf["sequential_return_ratios"],
        "normalized_determinant_real": ndf["normalized_determinant_real"],
        "normalized_determinant_imag": ndf["normalized_determinant_imag"],
        "matrix_return_difference_determinant_real": determinant.real.tolist(),
        "matrix_return_difference_determinant_imag": determinant.imag.tolist(),
        "maximum_determinant_identity_error": float(np.max(np.abs(residual))),
        "minimum_absolute_schur_pivot": minimum_pivot_magnitude,
        "determinant_identity": "product_i(1 + sequential_RR_i) == det(I + L)",
        "measurement_scope": (
            "analytical Schur decomposition of a caller-supplied N×N return-ratio "
            "matrix; not a circuit extraction, topology validation, stable-base "
            "proof, Nyquist analysis or hardware stability qualification"
        ),
        "loop_gain_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
    }


def decompose_two_loop_return_ratio_matrix(
    frequency_hz: np.ndarray,
    return_ratio_matrix: np.ndarray,
    *,
    loop_names: tuple[str, str] = ("loop_1", "loop_2"),
    elimination_order: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Backward-compatible two-loop wrapper around the N-loop Schur routine."""
    return decompose_multi_loop_return_ratio_matrix(
        frequency_hz,
        return_ratio_matrix,
        loop_names=loop_names,
        elimination_order=elimination_order,
    )


def analyze_linear_base_poles(
    state_matrix: np.ndarray,
    *,
    stability_tolerance_per_s: float = 1e-9,
) -> dict[str, Any]:
    """Classify poles of an explicitly supplied continuous-time state model.

    The matrix is interpreted as x_dot = A x. This is a mathematical
    state-space check only: the function does not derive A from a SPICE deck
    or prove that the matrix represents an all-loops-nulled circuit.
    """
    matrix = np.asarray(state_matrix, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] == 0
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("state_matrix must be a non-empty finite square matrix.")
    tolerance = float(stability_tolerance_per_s)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("stability_tolerance_per_s must be finite and non-negative.")

    raw_poles = np.linalg.eigvals(matrix.astype(np.complex128))
    # Sort deterministically by real part then imaginary part. Keep conjugate
    # pairs explicit; rounding is presentation-only and never affects verdict.
    poles = sorted(
        (complex(pole) for pole in raw_poles),
        key=lambda pole: (float(pole.real), float(pole.imag)),
    )
    max_real = float(max(pole.real for pole in poles))
    if max_real < -tolerance:
        classification = "asymptotically_stable"
    elif max_real > tolerance:
        classification = "unstable"
    else:
        classification = "marginal_or_unresolved"

    pole_records = [
        {"real": float(pole.real), "imag": float(pole.imag)}
        for pole in poles
    ]
    return {
        "schema": "n2s.linear-base-pole-analysis/v1",
        "state_dimension": int(matrix.shape[0]),
        "state_matrix_per_s": matrix.tolist(),
        "poles_per_s": pole_records,
        "maximum_pole_real_part_per_s": max_real,
        "stability_tolerance_per_s": tolerance,
        "classification": classification,
        "all_poles_strictly_left_of_tolerance": bool(max_real < -tolerance),
        "interpretation": (
            "Eigenvalue classification for the caller-supplied continuous-time "
            "state model; not a SPICE topology audit, not proof of an all-loops-"
            "nulled circuit, and not a physical TIA stability conclusion."
        ),
    }


def derive_passive_rc_state_matrix(
    conductance_matrix_siemens: np.ndarray,
    capacitance_matrix_farad: np.ndarray,
    *,
    node_names: tuple[str, ...] | None = None,
    symmetry_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Derive x_dot = A x for a declared passive nodal RC network.

    The network is represented by G x + C x_dot = 0, where G and C are
    grounded nodal conductance/capacitance matrices. Both matrices must be
    finite, symmetric and positive definite; this excludes floating-node
    singularities and active/indefinite networks from this passive helper.

    This derives poles from an explicitly supplied RC model. It does not infer
    G/C from a SPICE deck, prove a loop-neutralization topology, or establish
    that the model represents a vendor TIA's all-loops-nulled base.
    """
    conductance = np.asarray(conductance_matrix_siemens, dtype=np.float64)
    capacitance = np.asarray(capacitance_matrix_farad, dtype=np.float64)
    if (
        conductance.ndim != 2
        or conductance.shape[0] != conductance.shape[1]
        or conductance.shape[0] == 0
        or not np.all(np.isfinite(conductance))
    ):
        raise ValueError("conductance_matrix_siemens must be a non-empty finite square matrix.")
    if capacitance.shape != conductance.shape or not np.all(np.isfinite(capacitance)):
        raise ValueError("capacitance_matrix_farad must be finite and match the conductance matrix shape.")
    tolerance = float(symmetry_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("symmetry_tolerance must be finite and non-negative.")
    scale_g = max(1.0, float(np.max(np.abs(conductance))))
    scale_c = max(1.0, float(np.max(np.abs(capacitance))))
    if not np.allclose(conductance, conductance.T, rtol=tolerance, atol=tolerance * scale_g):
        raise ValueError("Conductance matrix must be symmetric.")
    if not np.allclose(capacitance, capacitance.T, rtol=tolerance, atol=tolerance * scale_c):
        raise ValueError("Capacitance matrix must be symmetric.")
    try:
        np.linalg.cholesky(conductance)
    except np.linalg.LinAlgError:
        raise ValueError("Conductance matrix must be positive definite (grounded, passive RC network).") from None
    try:
        capacitance_factor = np.linalg.cholesky(capacitance)
    except np.linalg.LinAlgError:
        raise ValueError("Capacitance matrix must be positive definite (no floating or zero-capacitance states).") from None

    dimension = conductance.shape[0]
    if node_names is None:
        names = tuple(f"node_{index + 1}" for index in range(dimension))
    else:
        names = node_names
    if (
        not isinstance(names, tuple)
        or len(names) != dimension
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("node_names must contain one distinct non-empty name per state.")

    # Solve C A = -G rather than explicitly inverting C.
    state_matrix = -np.linalg.solve(capacitance, conductance)
    poles = np.linalg.eigvals(state_matrix.astype(np.complex128))
    sorted_poles = sorted(
        (complex(pole) for pole in poles),
        key=lambda pole: (float(pole.real), float(pole.imag)),
    )
    max_real = float(max(pole.real for pole in sorted_poles))
    return {
        "schema": "n2s.passive-rc-state-model/v1",
        "node_names": list(names),
        "state_dimension": int(dimension),
        "conductance_matrix_siemens": conductance.tolist(),
        "capacitance_matrix_farad": capacitance.tolist(),
        "state_matrix_per_s": state_matrix.tolist(),
        "poles_per_s": [
            {"real": float(pole.real), "imag": float(pole.imag)}
            for pole in sorted_poles
        ],
        "maximum_pole_real_part_per_s": max_real,
        "classification": (
            "asymptotically_stable" if max_real < 0.0
            else "marginal_or_unresolved" if max_real == 0.0
            else "unstable"
        ),
        "derivation": "state_matrix = -solve(C, G) for G*x + C*xdot = 0",
        "passivity_checks": {
            "conductance_symmetric": True,
            "capacitance_symmetric": True,
            "conductance_positive_definite": True,
            "capacitance_positive_definite": True,
        },
        "topology_inferred_from_spice": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "Pole classification for the explicitly declared passive nodal RC "
            "model. It is not extracted from a SPICE deck and is not evidence "
            "that this model is an all-loops-nulled TIA network."
        ),
    }


def derive_passive_rc_state_matrices_from_spice(
    deck_text: str,
    *,
    node_names: tuple[str, ...] | None = None,
    reference_node: str = "0",
    symmetry_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Derive grounded passive nodal G/C matrices from a strict R/C SPICE subset.

    Supported elements are independent two-terminal resistors and capacitors
    on one non-ground reference. Values must be positive finite SI numbers
    with optional SPICE suffixes. The routine rejects all other devices,
    directives, continuations, behavioral expressions, and floating nodes.
    It does not parse or linearize active macromodels or vendor TIA decks.
    """
    if not isinstance(deck_text, str) or not deck_text.strip():
        raise ValueError("deck_text must be a non-empty SPICE text deck.")
    if not isinstance(reference_node, str) or not reference_node.strip():
        raise ValueError("reference_node must be a non-empty node name.")
    reference = reference_node.casefold()
    if reference != "0":
        raise ValueError("Only SPICE node 0 is supported as the reference node.")

    suffixes = {
        "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
        "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
    }

    def parse_value(token: str, ref: str) -> float:
        match = re.fullmatch(
            r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([a-z]+)?",
            token,
            re.IGNORECASE,
        )
        if not match:
            raise ValueError(f"Passive element {ref} has an unsupported numeric value {token!r}.")
        value = float(match.group(1))
        suffix = (match.group(2) or "").casefold()
        # SPICE treats a bare 'm' as milli and 'meg' as mega. Trailing
        # alphabetic unit text after the first suffix is intentionally ignored.
        multiplier = 1.0
        if suffix:
            key = "meg" if suffix.startswith("meg") else suffix[0]
            if key not in suffixes:
                raise ValueError(f"Passive element {ref} has an unsupported value suffix {suffix!r}.")
            multiplier = suffixes[key]
        scaled = value * multiplier
        if not math.isfinite(scaled) or scaled <= 0.0:
            raise ValueError(f"Passive element {ref} must have a positive finite value.")
        return scaled

    devices: dict[str, tuple[str, str, str, float]] = {}
    nodes: set[str] = set()
    for line_number, raw in enumerate(deck_text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith((";", "$")):
            raise ValueError(
                f"Unsupported SPICE comment marker at line {line_number}; "
                "only full-line * comments are accepted."
            )
        if line.startswith("+") or line.startswith("."):
            raise ValueError(
                f"Unsupported SPICE continuation/directive at line {line_number}."
            )
        tokens = line.split()
        if len(tokens) != 4 or tokens[0][0].casefold() not in {"r", "c"}:
            raise ValueError(
                f"Unsupported SPICE element at line {line_number}; only four-token R/C branches are accepted."
            )
        ref, node_a, node_b, value_token = tokens
        key = ref.casefold()
        if key in devices:
            raise ValueError(f"Duplicate passive element reference {ref!r}.")
        a, b = node_a.casefold(), node_b.casefold()
        if a == b:
            raise ValueError(f"Passive element {ref} has identical terminals.")
        if a == reference and b == reference:
            raise ValueError(f"Passive element {ref} is connected only to ground.")
        value = parse_value(value_token, ref)
        devices[key] = (ref, a, b, value)
        if a != reference:
            nodes.add(a)
        if b != reference:
            nodes.add(b)

    if not nodes:
        raise ValueError("Passive RC deck has no non-reference nodes.")
    if node_names is None:
        ordered_nodes = tuple(sorted(nodes))
    else:
        if (
            not isinstance(node_names, tuple)
            or len(node_names) != len(nodes)
            or any(not isinstance(item, str) or not item.strip() for item in node_names)
            or len({item.casefold() for item in node_names}) != len(node_names)
            or {item.casefold() for item in node_names} != nodes
        ):
            raise ValueError("node_names must enumerate every non-ground node exactly once.")
        ordered_nodes = node_names
    index = {name.casefold(): position for position, name in enumerate(ordered_nodes)}
    conductance = np.zeros((len(ordered_nodes), len(ordered_nodes)), dtype=np.float64)
    capacitance = np.zeros_like(conductance)
    adjacency = {name: set() for name in nodes}
    for ref, a, b, value in devices.values():
        matrix = conductance if ref[0].casefold() == "r" else capacitance
        branch_value = 1.0 / value if ref[0].casefold() == "r" else value
        if a != reference:
            ia = index[a]
            matrix[ia, ia] += branch_value
        if b != reference:
            ib = index[b]
            matrix[ib, ib] += branch_value
        if a != reference and b != reference:
            ia, ib = index[a], index[b]
            matrix[ia, ib] -= branch_value
            matrix[ib, ia] -= branch_value
            adjacency[a].add(b)
            adjacency[b].add(a)
        elif a != reference:
            adjacency[a].add(reference)
        elif b != reference:
            adjacency[b].add(reference)

    # A node in either an R or C component must have a DC path to ground.
    # For this supported independent R/C subset, check connectivity using
    # resistor branches only; capacitors do not establish a DC reference.
    resistor_adjacency = {name: set() for name in nodes}
    grounded = set()
    for ref, a, b, value in devices.values():
        if ref[0].casefold() != "r":
            continue
        if a != reference and b != reference:
            resistor_adjacency[a].add(b)
            resistor_adjacency[b].add(a)
        elif a != reference:
            grounded.add(a)
        elif b != reference:
            grounded.add(b)
    reachable = set(grounded)
    pending = list(grounded)
    while pending:
        current = pending.pop()
        for neighbor in resistor_adjacency[current]:
            if neighbor not in reachable:
                reachable.add(neighbor)
                pending.append(neighbor)
    if reachable != nodes:
        floating = sorted(nodes - reachable)
        raise ValueError(
            "Passive RC deck contains nodes without a DC resistive path to ground: "
            + ", ".join(floating)
            + "."
        )

    model = derive_passive_rc_state_matrix(
        conductance,
        capacitance,
        node_names=ordered_nodes,
        symmetry_tolerance=symmetry_tolerance,
    )
    model.update({
        "schema": "n2s.passive-rc-netlist-state-model/v1",
        "reference_node": "0",
        "element_count": len(devices),
        "resistor_count": sum(ref[0].casefold() == "r" for ref, *_ in devices.values()),
        "capacitor_count": sum(ref[0].casefold() == "c" for ref, *_ in devices.values()),
        "element_inventory": [
            {"reference": ref, "node_a": a, "node_b": b, "value_si": value}
            for ref, a, b, value in devices.values()
        ],
        "topology_inferred_from_spice": True,
        "topology_scope": "strict independent two-terminal resistor/capacitor network only",
        "active_devices_supported": False,
        "vendor_tia_model_supported": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "G/C matrices and poles derived from the supplied passive R/C deck. "
            "Active devices, subcircuits, controlled sources, and vendor TIA "
            "small-signal behavior are outside this extractor's scope."
        ),
    })
    return model


def generate_passive_rc_ngspice_pole_deck(
    conductance_matrix_siemens: np.ndarray,
    capacitance_matrix_farad: np.ndarray,
    *,
    output_node_names: tuple[str, ...] | None = None,
    pole_data_filename: str = "passive_rc_poles.dat",
) -> dict[str, Any]:
    """Create a passive nodal RC SPICE deck matching the supplied G/C model.

    Matrix off-diagonal terms are represented by pairwise resistors/capacitors;
    diagonal residuals are represented by shunts to ground. A diagonal term
    smaller than the sum of pairwise couplings is rejected because it would
    require a negative shunt component and would not describe a passive RC
    network in this representation.
    """
    model = derive_passive_rc_state_matrix(
        conductance_matrix_siemens, capacitance_matrix_farad
    )
    conductance = np.asarray(model["conductance_matrix_siemens"], dtype=np.float64)
    capacitance = np.asarray(model["capacitance_matrix_farad"], dtype=np.float64)
    dimension = model["state_dimension"]
    nodes = (
        tuple(f"n{index + 1}" for index in range(dimension))
        if output_node_names is None else output_node_names
    )
    if (
        not isinstance(nodes, tuple) or len(nodes) != dimension
        or any(not isinstance(node, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node) for node in nodes)
        or len({node.casefold() for node in nodes}) != dimension
    ):
        raise ValueError("output_node_names must contain distinct simple SPICE node names.")
    if (
        not isinstance(pole_data_filename, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", pole_data_filename)
    ):
        raise ValueError("pole_data_filename must be a simple local filename.")

    lines = [
        "* Passive nodal RC network generated from grounded G/C matrices.",
        "* pz analysis reports this RC network's natural poles; no TIA stability claim.",
        ".option numdgt=15",
    ]
    resistor_count = 0
    capacitor_count = 0
    for row in range(dimension):
        for column in range(row + 1, dimension):
            g = -float(conductance[row, column])
            c = -float(capacitance[row, column])
            if g < 0.0 or c < 0.0:
                raise ValueError("Off-diagonal G/C terms must be non-positive for passive pairwise branches.")
            if g > 0.0:
                lines.append(f"RCOUP_{row+1}_{column+1} {nodes[row]} {nodes[column]} {1.0/g:.16g}")
                resistor_count += 1
            if c > 0.0:
                lines.append(f"CCOUP_{row+1}_{column+1} {nodes[row]} {nodes[column]} {c:.16g}")
                capacitor_count += 1
        g_shunt = float(conductance[row, row] - np.sum(-conductance[row, np.arange(dimension) != row]))
        c_shunt = float(capacitance[row, row] - np.sum(-capacitance[row, np.arange(dimension) != row]))
        scale_g = max(float(np.max(np.abs(conductance))), 1.0)
        scale_c = max(float(np.max(np.abs(capacitance))), 1.0)
        if g_shunt < -1e-12 * scale_g or c_shunt < -1e-12 * scale_c:
            raise ValueError("G/C diagonal terms must dominate pairwise couplings for passive shunt realization.")
        g_shunt = max(g_shunt, 0.0)
        c_shunt = max(c_shunt, 0.0)
        if g_shunt > 0.0:
            lines.append(f"RSHUNT_{row+1} {nodes[row]} 0 {1.0/g_shunt:.16g}")
            resistor_count += 1
        if c_shunt > 0.0:
            lines.append(f"CSHUNT_{row+1} {nodes[row]} 0 {c_shunt:.16g}")
            capacitor_count += 1

    # A zero-volt test source adds no small-signal admittance, so it
    # excites the exact passive nodal network without changing its G/C poles.
    lines.append(f"ITEST 0 {nodes[0]} DC 0 AC 1")
    lines.extend([
        ".control",
        "set noaskquit",
        f"pz {nodes[0]} 0 0 {nodes[0]} cur pol",
        "print all",
        "quit",
        ".endc",
        ".end",
        "",
    ])
    return {
        "schema": "n2s.passive-rc-ngspice-pole-deck/v1",
        "deck": "\n".join(lines),
        "node_names": list(nodes),
        "pole_data_filename": pole_data_filename,
        "resistor_count": resistor_count,
        "capacitor_count": capacitor_count,
        "state_model": model,
        "pole_analysis_scope": "passive_rc_nodal_network_only",
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "This deck represents the supplied grounded passive RC G/C matrices. "
            "Its pz poles cross-check that declared RC model only; it is not an "
            "extracted vendor TIA or an all-loops-nulled feedback network."
        ),
    }


def run_passive_rc_ngspice_pole_analysis(
    pole_deck: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance_per_s: float = 1e-3,
) -> dict[str, Any]:
    """Run a generated passive RC deck and compare ngspice poles to G/C poles.

    ngspice's pz analysis uses a voltage-transfer numerator/denominator form.
    The deck grounds the output reference and uses a zero-volt input reference
    so the reported denominator poles are the network natural poles.
    """
    from .spice import run_ngspice

    if not isinstance(pole_deck, dict) or pole_deck.get("schema") != (
        "n2s.passive-rc-ngspice-pole-deck/v1"
    ):
        raise ValueError("pole_deck must come from generate_passive_rc_ngspice_pole_deck().")
    for name, value in (
        ("relative_tolerance", relative_tolerance),
        ("absolute_tolerance_per_s", absolute_tolerance_per_s),
    ):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    deck_path = destination / "passive_rc_poles.cir"
    deck_path.write_text(pole_deck["deck"], encoding="utf-8")
    simulation = run_ngspice(deck_path, destination)
    if simulation.get("exit_code") != 0:
        raise RuntimeError("ngspice passive RC pole analysis failed.")
    log_text = Path(simulation["log"]).read_text(encoding="utf-8", errors="replace")
    matches = re.findall(
        r"pole\s*\([^)]*\)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s*([+-])\s*([0-9.]+)(?:[eE]([+-]?\d+))?\s*j)?",
        log_text,
        re.IGNORECASE,
    )
    measured = []
    for real_text, sign, imag_mantissa, imag_exponent in matches:
        real = float(real_text)
        imag = 0.0
        if sign:
            imag = float(imag_mantissa) * (10.0 ** int(imag_exponent or 0))
            if sign == "-":
                imag = -imag
        measured.append(complex(real, imag))
    expected = sorted(
        (
            complex(item["real"], item["imag"])
            for item in pole_deck["state_model"]["poles_per_s"]
        ),
        key=lambda pole: (pole.real, pole.imag),
    )
    if len(measured) != len(expected):
        raise RuntimeError(
            "ngspice pz output did not contain the expected number of poles "
            f"(expected {len(expected)}, parsed {len(measured)})."
        )
    measured = sorted(measured, key=lambda pole: (pole.real, pole.imag))
    errors = [abs(actual - oracle) for actual, oracle in zip(measured, expected)]
    relative_errors = [
        error / abs(oracle) if abs(oracle) > 0.0
        else (0.0 if error == 0.0 else math.inf)
        for error, oracle in zip(errors, expected)
    ]
    matched = all(
        math.isclose(
            actual.real, oracle.real,
            rel_tol=relative_tolerance, abs_tol=absolute_tolerance_per_s
        )
        and math.isclose(
            actual.imag, oracle.imag,
            rel_tol=relative_tolerance, abs_tol=absolute_tolerance_per_s
        )
        for actual, oracle in zip(measured, expected)
    )
    if not matched:
        raise RuntimeError(
            "ngspice passive RC poles differ from G/C eigenvalues "
            f"(maximum absolute error {max(errors):.6g} per second)."
        )
    report = {
        "schema": "n2s.passive-rc-ngspice-pole-analysis/v1",
        "simulation_performed": True,
        "simulation": simulation,
        "state_model": pole_deck["state_model"],
        "expected_poles_per_s": [
            {"real": pole.real, "imag": pole.imag} for pole in expected
        ],
        "ngspice_poles_per_s": [
            {"real": pole.real, "imag": pole.imag} for pole in measured
        ],
        "maximum_absolute_pole_error_per_s": max(errors, default=0.0),
        "maximum_relative_pole_error": max(relative_errors, default=0.0),
        "relative_tolerance": float(relative_tolerance),
        "absolute_tolerance_per_s": float(absolute_tolerance_per_s),
        "pole_match": matched,
        "pole_analysis_scope": "passive_rc_nodal_network_only",
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
    }
    (destination / "passive_rc_pole_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def generate_dc_restored_coupled_feedback_port_reference_decks(
    *,
    matrix_gains: tuple[tuple[float, float], tuple[float, float]] = (
        (2.0, 0.35), (-0.2, 1.5)
    ),
    pole_frequencies_hz: tuple[tuple[float, float], tuple[float, float]] = (
        (1e3, 5e3), (8e3, 2e4)
    ),
    reference_voltage_v: float = 0.5,
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 50,
    injection_resistance_ohm: float = 1e3,
) -> dict[str, Any]:
    """Generate a paired, DC-restored two-port feedback-branch reference.

    Each feedback port contains a DC restoration resistor and an AC injection
    source in series. The source is 0 V DC in both runs, preserving the same
    operating point; one port receives 1 V AC while the other is AC-nulled.
    The known controlled linear return map is provided as an independent
    analytical oracle. This validates the port fixture and paired-run mechanics,
    not a universal Tian mapping or a physical op-amp loop-break topology.
    """
    gains = np.asarray(matrix_gains, dtype=np.float64)
    poles = np.asarray(pole_frequencies_hz, dtype=np.float64)
    if gains.shape != (2, 2) or not np.all(np.isfinite(gains)):
        raise ValueError("matrix_gains must be a finite 2x2 matrix.")
    if poles.shape != (2, 2) or not np.all(np.isfinite(poles)) or np.any(poles <= 0):
        raise ValueError("pole_frequencies_hz must be a positive finite 2x2 matrix.")
    scalars = {
        "reference_voltage_v": reference_voltage_v,
        "start_frequency_hz": start_frequency_hz,
        "stop_frequency_hz": stop_frequency_hz,
        "injection_resistance_ohm": injection_resistance_ohm,
    }
    for name, value in scalars.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if injection_resistance_ohm <= 0:
        raise ValueError("injection_resistance_ohm must be positive.")
    if type(points_per_decade) is not int or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    capacitances = 1.0 / (2.0 * np.pi * injection_resistance_ohm * poles)

    def make_deck(excited_port: int) -> str:
        lines = [
            "* N2S DC-restored coupled feedback-port reference; not a physical TIA.",
            ".option numdgt=15",
            f"VREF REF 0 DC {reference_voltage_v:.16g}",
        ]
        for port in range(2):
            # The series DC restoration resistor and injection source remain
            # present in both runs. Only the AC source magnitude changes.
            lines.extend([
                f"V_INJ_{port + 1} port_src_{port + 1} port_ret_{port + 1} "
                f"DC 0 AC {1 if port == excited_port else 0}",
                f"R_RESTORE_{port + 1} port_ret_{port + 1} REF "
                f"{injection_resistance_ohm:.16g}",
            ])
        for row in range(2):
            for column in range(2):
                suffix = f"{row + 1}_{column + 1}"
                lines.extend([
                    f"E_MAP_{suffix} pre_{suffix} 0 port_src_{column + 1} 0 "
                    f"{gains[row, column]:.16g}",
                    f"R_POLE_{suffix} pre_{suffix} state_{suffix} "
                    f"{injection_resistance_ohm:.16g}",
                    f"C_POLE_{suffix} state_{suffix} 0 {capacitances[row, column]:.16g}",
                ])
            expression = "+".join(
                f"V(state_{row + 1}_{column + 1})" for column in range(2)
            )
            lines.append(f"B_RETURN_{row + 1} ret_{row + 1} 0 V = {{{expression}}}")
        lines.extend([
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            "op",
            "print v(port_src_1)",
            "print v(port_src_2)",
            "print v(port_ret_1)",
            "print v(port_ret_2)",
            "print v(ret_1)",
            "print v(ret_2)",
            "let dc_port_1 = v(port_src_1)",
            "let dc_port_2 = v(port_src_2)",
            "let dc_restore_current_1 = (v(port_ret_1)-v(REF))/{:.16g}".format(injection_resistance_ohm),
            "let dc_restore_current_2 = (v(port_ret_2)-v(REF))/{:.16g}".format(injection_resistance_ohm),
            "ac dec {} {} {}".format(
                points_per_decade, start_frequency_hz, stop_frequency_hz
            ),
            "wrdata feedback_port_ac.dat v(ret_1) v(ret_2)",
            "quit",
            ".endc",
            ".end",
            "",
        ])
        return "\n".join(lines)

    return {
        "schema": "n2s.dc-restored-coupled-feedback-reference/v1",
        "dimension": 2,
        "matrix_gains": gains.tolist(),
        "pole_frequencies_hz": poles.tolist(),
        "reference_voltage_v": float(reference_voltage_v),
        "injection_resistance_ohm": float(injection_resistance_ohm),
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "voltage_injection_decks": [make_deck(0), make_deck(1)],
        "injection_contract": {
            "dc_source_value_v": 0.0,
            "excited_ac_source_value_v": 1.0,
            "non_excited_ac_source_value_v": 0.0,
            "dc_restoration_resistor_per_port": True,
            "restoration_reference_node": "REF",
            "reference_node_ac_grounded": True,
            "dc_operating_point_preserved_by_source_pair": True,
        },
        "measurement_mapping": {
            "column_1": "V(RET_1), V(RET_2) from port-1 excitation",
            "column_2": "V(RET_1), V(RET_2) from port-2 excitation",
        },
        "scope": (
            "DC-restored AC basis excitation of a controlled two-port reference; "
            "not a Tian return-ratio extraction, not an op-amp feedback loop, "
            "and not physical TIA stability qualification"
        ),
        "simulation_performed": False,
    }


def run_dc_restored_coupled_feedback_port_reference_analysis(
    reference: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance: float = 2e-7,
) -> dict[str, Any]:
    """Run paired DC-restored port excitations and verify the complex matrix."""
    import json
    import re
    from .spice import run_ngspice

    if not isinstance(reference, dict) or reference.get("schema") != (
        "n2s.dc-restored-coupled-feedback-reference/v1"
    ):
        raise ValueError("reference must come from the DC-restored feedback reference generator.")
    decks = reference.get("voltage_injection_decks")
    if reference.get("dimension") != 2 or not isinstance(decks, list) or len(decks) != 2:
        raise ValueError("reference must contain exactly two independent port-excitation decks.")
    for name, value in (
        ("relative_tolerance", relative_tolerance),
        ("absolute_tolerance", absolute_tolerance),
    ):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    contract = reference.get("injection_contract")
    if not isinstance(contract, dict):
        raise ValueError("reference must include an injection_contract mapping.")
    expected_contract = {
        "dc_source_value_v": 0.0,
        "excited_ac_source_value_v": 1.0,
        "non_excited_ac_source_value_v": 0.0,
        "dc_restoration_resistor_per_port": True,
        "restoration_reference_node": "REF",
        "reference_node_ac_grounded": True,
        "dc_operating_point_preserved_by_source_pair": True,
    }
    if contract != expected_contract:
        raise ValueError("Feedback reference injection_contract does not match the supported DC-restoration contract.")
    declared_resistance = float(reference.get("injection_resistance_ohm", float("nan")))
    declared_reference_voltage = float(reference.get("reference_voltage_v", float("nan")))
    if not math.isfinite(declared_resistance) or declared_resistance <= 0:
        raise ValueError("Feedback reference injection_resistance_ohm must be positive and finite.")
    if not math.isfinite(declared_reference_voltage):
        raise ValueError("Feedback reference reference_voltage_v must be finite.")
    source_ac_values = []
    for port_index, deck_text in enumerate(decks, start=1):
        devices = {}
        in_control = False
        for line_number, raw_line in enumerate(deck_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("*"):
                continue
            directive = line.casefold()
            if directive == ".control":
                if in_control:
                    raise ValueError(f"Nested .control block in feedback excitation {port_index}.")
                in_control = True
                continue
            if directive == ".endc":
                if not in_control:
                    raise ValueError(f"Unexpected .endc in feedback excitation {port_index}.")
                in_control = False
                continue
            if in_control:
                continue
            if line.startswith("+"):
                raise ValueError("Feedback reference deck continuations are not supported.")
            tokens = line.split()
            key = tokens[0].casefold()
            if key.startswith("."):
                if key not in {".option", ".temp", ".title", ".end"}:
                    raise ValueError(
                        f"Unsupported topology-bearing directive {tokens[0]!r} "
                        f"in feedback excitation {port_index}."
                    )
                continue
            if key in devices:
                raise ValueError(f"Duplicate device {tokens[0]!r} in feedback excitation {port_index}.")
            if key[0] not in {"v", "r", "e", "c", "b"}:
                raise ValueError(
                    f"Unsupported topology-bearing device {tokens[0]!r} "
                    f"in feedback excitation {port_index}."
                )
            devices[key] = tokens
        if in_control:
            raise ValueError(f"Unterminated .control block in feedback excitation {port_index}.")
        for source_index in (1, 2):
            source = devices.get(f"v_inj_{source_index}")
            restore = devices.get(f"r_restore_{source_index}")
            if (
                source is None or len(source) != 7
                or source[1].casefold() != f"port_src_{source_index}"
                or source[2].casefold() != f"port_ret_{source_index}"
                or source[3].casefold() != "dc"
                or source[5].casefold() != "ac"
            ):
                raise ValueError(f"Feedback excitation {port_index} has an invalid V_INJ_{source_index} source topology or DC/AC declaration.")
            try:
                source_dc = float(source[4])
                source_ac = float(source[6])
            except ValueError:
                raise ValueError(f"V_INJ_{source_index} has a non-numeric DC/AC value.") from None
            if source_dc != 0.0 or not math.isfinite(source_ac):
                raise ValueError(f"V_INJ_{source_index} must have finite AC magnitude and exactly zero DC.")
            if restore is None or len(restore) != 4 or restore[1].casefold() != f"port_ret_{source_index}" or restore[2].casefold() != "ref":
                raise ValueError(f"R_RESTORE_{source_index} must connect port_ret_{source_index} to REF.")
            try:
                restore_ohm = float(restore[3])
            except ValueError:
                raise ValueError(f"R_RESTORE_{source_index} must have a numeric resistance.") from None
            if not math.isfinite(restore_ohm) or not math.isclose(restore_ohm, declared_resistance, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"R_RESTORE_{source_index} differs from the declared injection resistance.")
            source_ac_values.append((port_index, source_index, source_ac))
        vref = devices.get("vref")
        if (
            vref is None or len(vref) != 5
            or vref[1].casefold() != "ref" or vref[2] != "0"
            or vref[3].casefold() != "dc"
        ):
            raise ValueError(f"Feedback excitation {port_index} is missing the VREF source to ground or its DC declaration.")
        try:
            vref_dc = float(vref[4])
        except ValueError:
            raise ValueError("VREF must declare a numeric DC value.") from None
        if vref_dc != declared_reference_voltage:
            raise ValueError("VREF must retain its declared DC value.")
        unexpected_reference_sources = [
            name for name in devices
            if name.startswith("vref") and name != "vref"
        ]
        if unexpected_reference_sources:
            raise ValueError(
                "Feedback reference deck contains unexpected reference-voltage sources."
            )
        if "ac" in [token.casefold() for token in vref[5:]]:
            raise ValueError("VREF is DC-only in this reference and must therefore be AC-grounded.")
        expected_references = {
            "vref", "v_inj_1", "v_inj_2", "r_restore_1", "r_restore_2",
            "e_map_1_1", "e_map_1_2", "e_map_2_1", "e_map_2_2",
            "r_pole_1_1", "r_pole_1_2", "r_pole_2_1", "r_pole_2_2",
            "c_pole_1_1", "c_pole_1_2", "c_pole_2_1", "c_pole_2_2",
            "b_return_1", "b_return_2",
        }
        if set(devices) != expected_references:
            missing = sorted(expected_references - set(devices))
            unexpected = sorted(set(devices) - expected_references)
            raise ValueError(
                f"Feedback excitation {port_index} device inventory mismatch "
                f"(missing={missing}, unexpected={unexpected})."
            )
        for row in (1, 2):
            for column in (1, 2):
                suffix = f"{row}_{column}"
                gain = devices[f"e_map_{suffix}"]
                resistor = devices[f"r_pole_{suffix}"]
                capacitor = devices[f"c_pole_{suffix}"]
                expected_gain = float(reference["matrix_gains"][row - 1][column - 1])
                expected_capacitance = 1.0 / (
                    2.0 * math.pi * declared_resistance
                    * float(reference["pole_frequencies_hz"][row - 1][column - 1])
                )
                try:
                    gain_value = float(gain[5])
                    resistor_value = float(resistor[3])
                    capacitor_value = float(capacitor[3])
                except (IndexError, ValueError):
                    raise ValueError(
                        f"Feedback excitation {port_index} has malformed map branch {suffix}."
                    ) from None
                if (
                    len(gain) != 6 or gain[1].casefold() != f"pre_{suffix}"
                    or gain[2] != "0" or gain[3].casefold() != f"port_src_{column}"
                    or gain[4] != "0" or not math.isclose(gain_value, expected_gain, rel_tol=1e-12, abs_tol=0.0)
                ):
                    raise ValueError(
                        f"Feedback excitation {port_index} map branch E_MAP_{suffix} "
                        "does not match the declared gain and port mapping."
                    )
                if (
                    len(resistor) != 4 or resistor[1].casefold() != f"pre_{suffix}"
                    or resistor[2].casefold() != f"state_{suffix}"
                    or not math.isclose(resistor_value, declared_resistance, rel_tol=1e-12, abs_tol=0.0)
                ):
                    raise ValueError(
                        f"Feedback excitation {port_index} resistor R_POLE_{suffix} "
                        "does not match the declared state branch."
                    )
                if (
                    len(capacitor) != 4 or capacitor[1].casefold() != f"state_{suffix}"
                    or capacitor[2] != "0"
                    or not math.isclose(capacitor_value, expected_capacitance, rel_tol=1e-12, abs_tol=0.0)
                ):
                    raise ValueError(
                        f"Feedback excitation {port_index} capacitor C_POLE_{suffix} "
                        "does not match the declared pole."
                    )
        for row in (1, 2):
            returned = devices[f"b_return_{row}"]
            expected_expression = f"v(state_{row}_1)+v(state_{row}_2)"
            actual_expression = " ".join(returned[5:]).casefold()
            normalized_expression = re.sub(r"\s+", "", actual_expression)
            if (
                len(returned) < 6 or returned[1].casefold() != f"ret_{row}"
                or returned[2] != "0" or returned[3].casefold() != "v"
                or returned[4] != "="
                or normalized_expression.strip("{}") != expected_expression
            ):
                raise ValueError(
                    f"Feedback excitation {port_index} B_RETURN_{row} "
                    "does not sum the declared row states."
                )
        controls = [line.strip().casefold() for line in deck_text.splitlines() if line.strip().casefold() == ".control"]
        if len(controls) != 1:
            raise ValueError(f"Feedback excitation {port_index} must contain exactly one .control block.")

    expected_columns = {
        (1, 1): 1.0, (1, 2): 0.0,
        (2, 1): 0.0, (2, 2): 1.0,
    }
    if {(run, source): value for run, source, value in source_ac_values} != expected_columns:
        raise ValueError("Feedback excitation decks must contain the exact two-port unit-basis AC source pattern.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    columns = []
    frequencies = None
    dc_checks = []
    run_reports = []
    operating_points = []
    for port_index, deck_text in enumerate(decks):
        if not isinstance(deck_text, str) or not deck_text.strip():
            raise ValueError("Each feedback-port reference deck must be non-empty.")
        run_dir = destination / f"port_{port_index + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "feedback_port_reference.cir"
        deck_path.write_text(deck_text, encoding="utf-8")
        simulation = run_ngspice(deck_path, run_dir)
        if simulation.get("exit_code") != 0:
            raise RuntimeError(f"ngspice feedback-port excitation {port_index + 1} failed.")
        data_path = run_dir / "feedback_port_ac.dat"
        parsed = parse_ngspice_complex_ac_wrdata(
            data_path, vector_names=("return_1", "return_2")
        )
        current_frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        if frequencies is None:
            frequencies = current_frequency
        elif (
            frequencies.shape != current_frequency.shape
            or not np.allclose(frequencies, current_frequency, rtol=1e-10, atol=0.0)
        ):
            raise ValueError("Feedback-port excitation frequency grids must match.")
        columns.append(np.column_stack([
            np.asarray(parsed["phasors"][name], dtype=np.complex128)
            for name in ("return_1", "return_2")
        ]))
        deck_commands = [
            line.strip().lower()
            for line in deck_text.splitlines()
            if line.strip() and not line.lstrip().startswith("*")
        ]
        output_voltages = simulation.get("output_voltages", {})
        required_op_nodes = (
            "port_src_1", "port_src_2", "port_ret_1", "port_ret_2", "ret_1", "ret_2"
        )
        if not simulation.get("all_output_voltages_parsed") or any(
            node not in output_voltages for node in required_op_nodes
        ):
            raise RuntimeError(
                "ngspice did not report every required DC operating-point probe "
                f"for feedback-port excitation {port_index + 1}."
            )
        operating_point = {
            node: float(output_voltages[node]) for node in required_op_nodes
        }
        operating_points.append(operating_point)
        injection_source_voltages = {
            "port_1_v": operating_point["port_src_1"] - operating_point["port_ret_1"],
            "port_2_v": operating_point["port_src_2"] - operating_point["port_ret_2"],
        }
        source_dc_errors = {
            node: float(value)
            for node, value in injection_source_voltages.items()
        }
        restoration_currents = {
            "port_1_a": (
                operating_point["port_ret_1"] - float(reference["reference_voltage_v"])
            ) / float(reference["injection_resistance_ohm"]),
            "port_2_a": (
                operating_point["port_ret_2"] - float(reference["reference_voltage_v"])
            ) / float(reference["injection_resistance_ohm"]),
        }
        dc_checks.append({
            "excitation_port": port_index + 1,
            "operating_point_v": operating_point,
            "injection_source_dc_voltage_v": source_dc_errors,
            "restoration_current_a": restoration_currents,
            "zero_dc_injection_sources": sum(
                line.strip().upper().startswith("V_INJ_") and " DC 0 AC " in line.upper()
                for line in deck_text.splitlines()
            ),
            "restoration_resistors": sum(
                line.strip().upper().startswith("R_RESTORE_")
                and len(line.strip().split()) >= 4
                and line.strip().upper().split()[2] == "REF"
                for line in deck_text.splitlines()
            ),
            "operating_point_analysis_command_present": any(
                command == "op" for command in deck_commands
            ),
        })
        run_reports.append({
            "excitation_port": port_index + 1,
            "simulation": simulation,
            "data_file": str(data_path),
        })

    assert frequencies is not None
    measured = np.stack(columns, axis=2)
    gains = np.asarray(reference.get("matrix_gains"), dtype=np.float64)
    poles = np.asarray(reference.get("pole_frequencies_hz"), dtype=np.float64)
    if gains.shape != (2, 2) or poles.shape != (2, 2):
        raise ValueError("Reference analytical matrix metadata must be 2x2.")
    expected = gains[None, :, :] / (
        1.0 + 1j * frequencies[:, None, None] / poles[None, :, :]
    )
    if measured.shape != expected.shape:
        raise ValueError("Measured feedback-port matrix has an unexpected shape.")
    maximum_error = float(np.max(np.abs(measured - expected)))
    matched = bool(np.allclose(
        measured, expected, rtol=relative_tolerance, atol=absolute_tolerance
    ))
    if not matched:
        raise RuntimeError(
            f"Measured feedback-port matrix differs from analytical reference "
            f"(max error {maximum_error:.6g})."
        )
    if any(
        item["zero_dc_injection_sources"] != 2
        or item["restoration_resistors"] != 2
        or not item["operating_point_analysis_command_present"]
        for item in dc_checks
    ):
        raise ValueError("Both runs must contain two zero-DC injections, two REF-connected restoration resistors, and an operating-point analysis command.")
    operating_point_reference = operating_points[0]
    operating_point_deltas = {
        node: float(operating_points[1][node] - operating_point_reference[node])
        for node in operating_point_reference
    }
    operating_point_maximum_delta = max(
        (abs(value) for value in operating_point_deltas.values()), default=0.0
    )
    source_dc_voltage_maximum = max(
        (
            abs(value)
            for check in dc_checks
            for value in check["injection_source_dc_voltage_v"].values()
        ),
        default=0.0,
    )
    source_dc_voltage_matched = source_dc_voltage_maximum <= absolute_tolerance
    restoration_current_maximum = max(
        (
            abs(value)
            for check in dc_checks
            for value in check["restoration_current_a"].values()
        ),
        default=0.0,
    )
    operating_point_matched = bool(np.allclose(
        np.asarray(list(operating_points[0].values()), dtype=np.float64),
        np.asarray(list(operating_points[1].values()), dtype=np.float64),
        rtol=relative_tolerance,
        atol=absolute_tolerance,
    ))
    if not source_dc_voltage_matched:
        raise RuntimeError(
            "DC injection source pairs changed the declared zero-DC source condition "
            f"(maximum absolute source voltage {source_dc_voltage_maximum:.6g} V)."
        )
    if restoration_current_maximum > absolute_tolerance / float(reference["injection_resistance_ohm"]):
        raise RuntimeError(
            "DC restoration path carries unexpected current "
            f"({restoration_current_maximum:.6g} A)."
        )
    if not operating_point_matched:
        raise RuntimeError(
            "DC-restored paired excitations changed the reference operating point "
            f"(maximum node-voltage delta {operating_point_maximum_delta:.6g} V)."
        )
    report = {
        "schema": "n2s.dc-restored-coupled-feedback-analysis/v1",
        "dimension": 2,
        "frequency_hz": frequencies.tolist(),
        "measured_matrix_real": measured.real.tolist(),
        "measured_matrix_imag": measured.imag.tolist(),
        "maximum_absolute_matrix_error": maximum_error,
        "relative_tolerance": float(relative_tolerance),
        "absolute_tolerance": float(absolute_tolerance),
        "reference_match": matched,
        "dc_injection_contract": reference["injection_contract"],
        "dc_checks": dc_checks,
        "operating_point_match": operating_point_matched,
        "injection_source_dc_voltage_maximum_absolute_v": source_dc_voltage_maximum,
        "injection_source_dc_voltage_match": source_dc_voltage_matched,
        "restoration_current_maximum_absolute_a": restoration_current_maximum,
        "operating_point_reference_v": operating_point_reference,
        "operating_point_voltage_delta_v": operating_point_deltas,
        "operating_point_maximum_absolute_delta_v": operating_point_maximum_delta,
        "excitation_runs": run_reports,
        "simulation_performed": True,
        "measurement_scope": (
            "ngspice matrix extraction from DC-restored AC-only basis excitation "
            "of a controlled reference; not a Tian return-ratio extraction, "
            "not physical TIA feedback instrumentation or stability qualification"
        ),
    }
    (destination / "dc_restored_feedback_port_reference_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report



def generate_series_injection_port_reference_decks(
    *,
    resistance_ohm: float = 1e3,
    capacitance_f: float = 1e-9,
    injection_voltage_v: float = 0.1,
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 40,
) -> dict[str, Any]:
    """Build paired source-port AC fixtures with known impedance and polarity.

    The test load is a parallel RC to ground. The series AC source is driven
    in both orientations, while the source current is exported using ngspice's
    i(Vsource) convention. The analytical source current therefore predicts
    the sign as well as the complex impedance-dependent magnitude/phase.

    This calibrates source-port phasor parsing and polarity for this fixture;
    it is not a Tian return-ratio measurement or a physical TIA loop break.
    """
    scalars = {
        "resistance_ohm": resistance_ohm,
        "capacitance_f": capacitance_f,
        "injection_voltage_v": injection_voltage_v,
        "start_frequency_hz": start_frequency_hz,
        "stop_frequency_hz": stop_frequency_hz,
    }
    for name, value in scalars.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if resistance_ohm <= 0 or capacitance_f <= 0 or injection_voltage_v <= 0:
        raise ValueError("R, C and injection voltage must be positive.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if not isinstance(points_per_decade, int) or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    def deck_for_orientation(orientation: str) -> str:
        if orientation == "forward":
            source = f"VINJ port 0 DC 0 AC {injection_voltage_v:.16g}"
        elif orientation == "reversed":
            source = f"VINJ 0 port DC 0 AC {injection_voltage_v:.16g}"
        else:
            raise ValueError("Unknown source orientation.")
        return "\n".join([
            "* N2S series-injection source-port calibration fixture.",
            "* Parallel-RC load; not a physical amplifier or Tian loop reference.",
            ".option numdgt=15",
            source,
            f"RLOAD port 0 {resistance_ohm:.16g}",
            f"CLOAD port 0 {capacitance_f:.16g}",
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            "ac dec {} {} {}".format(
                points_per_decade, start_frequency_hz, stop_frequency_hz
            ),
            "let measured_port_voltage = v(port)",
            "let measured_source_current = i(VINJ)",
            "wrdata series_injection_port_ac.dat measured_port_voltage measured_source_current",
            "quit",
            ".endc",
            ".end",
            "",
        ])

    return {
        "schema": "n2s.series-injection-port-reference-decks/v1",
        "resistance_ohm": float(resistance_ohm),
        "capacitance_f": float(capacitance_f),
        "injection_voltage_v": float(injection_voltage_v),
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "orientations": ["forward", "reversed"],
        "decks": [deck_for_orientation("forward"), deck_for_orientation("reversed")],
        "measurement_scope": (
            "paired ngspice series-source voltage/current sign calibration on a "
            "known passive RC load only; not Tian return ratio or amplifier stability"
        ),
        "simulation_performed": False,
    }


def run_series_injection_port_reference_analysis(
    reference_decks: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance: float = 2e-8,
) -> dict[str, Any]:
    """Run both source orientations and compare complex phasors to exact RC theory."""
    import json
    from .spice import run_ngspice

    if not isinstance(reference_decks, dict) or reference_decks.get("schema") != (
        "n2s.series-injection-port-reference-decks/v1"
    ):
        raise ValueError("reference_decks must come from generate_series_injection_port_reference_decks().")
    decks = reference_decks.get("decks")
    if not isinstance(decks, list) or len(decks) != 2:
        raise ValueError("Reference must contain forward and reversed decks.")
    for name, value in {
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
    }.items():
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    resistance = float(reference_decks["resistance_ohm"])
    capacitance = float(reference_decks["capacitance_f"])
    drive = float(reference_decks["injection_voltage_v"])
    records = []
    frequencies = None
    for index, orientation in enumerate(("forward", "reversed")):
        run_dir = destination / orientation
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "series_injection_port_reference.cir"
        deck_path.write_text(decks[index], encoding="utf-8")
        simulation = run_ngspice(deck_path, run_dir)
        if simulation.get("exit_code") != 0:
            raise RuntimeError(f"ngspice {orientation} source-port reference failed.")
        parsed = parse_ngspice_complex_ac_wrdata(
            run_dir / "series_injection_port_ac.dat",
            vector_names=("measured_port_voltage", "measured_source_current"),
        )
        frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        if frequencies is None:
            frequencies = frequency
        elif frequencies.shape != frequency.shape or not np.allclose(
            frequencies, frequency, rtol=1e-10, atol=0.0
        ):
            raise ValueError("Forward/reversed source-port frequency grids differ.")

        voltage = np.asarray(
            parsed["phasors"]["measured_port_voltage"], dtype=np.complex128
        )
        current = np.asarray(
            parsed["phasors"]["measured_source_current"], dtype=np.complex128
        )
        omega = 2.0 * np.pi * frequency
        admittance = 1.0 / resistance + 1j * omega * capacitance
        expected_voltage = np.full(
            frequency.shape,
            drive if orientation == "forward" else -drive,
            dtype=np.complex128,
        )
        # ngspice reports i(VINJ) from the source's first listed node to
        # its second listed node. For the forward deck that direction is
        # opposite the passive load current. In the reversed deck the
        # source pins are swapped, so the reported branch current has the
        # opposite sign while the physical port voltage also reverses.
        expected_current = -drive * admittance
        voltage_error = float(np.max(np.abs(voltage - expected_voltage)))
        current_error = float(np.max(np.abs(current - expected_current)))
        if not np.allclose(
            voltage, expected_voltage,
            rtol=relative_tolerance, atol=absolute_tolerance
        ):
            raise RuntimeError(f"{orientation} source voltage polarity failed.")
        if not np.allclose(
            current, expected_current,
            rtol=relative_tolerance, atol=absolute_tolerance
        ):
            raise RuntimeError(f"{orientation} source current sign/phasor failed.")
        records.append({
            "orientation": orientation,
            "simulation_performed": True,
            "ngspice_exit_code": simulation.get("exit_code"),
            "sample_count": int(frequency.size),
            "maximum_source_voltage_absolute_error_v": voltage_error,
            "maximum_source_current_absolute_error_a": current_error,
            "source_current_sign_convention": (
                "i(VINJ), positive into the source positive terminal"
            ),
            "source_voltage_polarity_verified": True,
            "source_current_sign_and_complex_phasor_verified": True,
        })

    report = {
        "schema": "n2s.series-injection-port-reference-analysis/v1",
        "frequency_hz": frequencies.tolist(),
        "orientation_runs": records,
        "validation": {
            "passed": len(records) == 2 and all(
                item["source_voltage_polarity_verified"]
                and item["source_current_sign_and_complex_phasor_verified"]
                for item in records
            ),
            "both_source_orientations_verified": True,
            "source_current_sign_convention_calibrated": True,
            "return_ratio_extracted": False,
            "stability_conclusion": "not_provided",
        },
        "measurement_scope": (
            "ngspice source-port polarity and current-sign calibration on a "
            "known parallel-RC load; not a loop-gain measurement or physical TIA qualification"
        ),
        "simulation_performed": True,
    }
    (destination / "series_injection_port_reference_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def generate_coupled_multi_loop_reference_decks(
    *,
    matrix_gains: tuple[tuple[float, ...], ...],
    pole_frequencies_hz: tuple[tuple[float, ...], ...],
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 50,
    branch_resistance_ohm: float = 1e3,
) -> dict[str, Any]:
    """Generate N independent ngspice basis-excitation decks for a coupled return map.

    Each deck excites exactly one port with 1 V AC, with all other injection
    ports AC-nulled. A first-order branch is generated for every matrix entry:
    L_ij(s) = gain_ij / (1 + s/(2*pi*fp_ij)). The returned matrix is a
    controlled transfer fixture, not a physical loop-break implementation.
    """
    gains = np.asarray(matrix_gains, dtype=np.float64)
    poles = np.asarray(pole_frequencies_hz, dtype=np.float64)
    if (
        gains.ndim != 2 or gains.shape[0] != gains.shape[1] or gains.shape[0] < 2
        or not np.all(np.isfinite(gains))
    ):
        raise ValueError("matrix_gains must be a finite square matrix with dimension >= 2.")
    dimension = int(gains.shape[0])
    if poles.shape != gains.shape or not np.all(np.isfinite(poles)) or np.any(poles <= 0):
        raise ValueError("pole_frequencies_hz must be a positive finite matrix matching matrix_gains.")
    for name, value in {
        "start_frequency_hz": start_frequency_hz,
        "stop_frequency_hz": stop_frequency_hz,
        "branch_resistance_ohm": branch_resistance_ohm,
    }.items():
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if branch_resistance_ohm <= 0:
        raise ValueError("branch_resistance_ohm must be positive.")
    if type(points_per_decade) is not int or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    capacitances = 1.0 / (2.0 * np.pi * branch_resistance_ohm * poles)
    decks: list[str] = []
    excitation_columns: list[dict[str, Any]] = []
    for excitation_column in range(dimension):
        lines = [
            "* N2S coupled N-loop linear multiport reference.",
            "* Abstract transfer-matrix fixture; not a physical amplifier model.",
            ".option numdgt=15",
        ]
        for column in range(dimension):
            lines.append(
                f"VTEST_{column+1} inj_{column+1} 0 DC 0 AC "
                f"{1 if column == excitation_column else 0}"
            )
        for row in range(dimension):
            for column in range(dimension):
                gain = float(gains[row, column])
                capacitance = float(capacitances[row, column])
                lines.extend([
                    f"EGAIN_{row+1}_{column+1} pre_{row+1}_{column+1} 0 inj_{column+1} 0 {gain:.16g}",
                    f"RPOLE_{row+1}_{column+1} pre_{row+1}_{column+1} branch_{row+1}_{column+1} {branch_resistance_ohm:.16g}",
                    f"CPOLE_{row+1}_{column+1} branch_{row+1}_{column+1} 0 {capacitance:.16g}",
                ])
            expression = "+".join(
                f"V(branch_{row+1}_{column+1})"
                for column in range(dimension)
            )
            lines.append(
                f"B_RETURN_{row+1} ret_{row+1} 0 V = {{{expression}}}"
            )
        lines.extend([
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            "op",
            "ac dec {} {} {}".format(
                points_per_decade, start_frequency_hz, stop_frequency_hz
            ),
            "wrdata coupled_return_matrix_ac.dat "
            + " ".join(f"v(ret_{row+1})" for row in range(dimension)),
            "quit",
            ".endc",
            ".end",
            "",
        ])
        decks.append("\n".join(lines))
        excitation_columns.append({
            "column": excitation_column,
            "sources": {
                f"VTEST_{column+1}": (
                    "1 V AC" if column == excitation_column else "0 V AC"
                )
                for column in range(dimension)
            },
        })
    return {
        "schema": "n2s.coupled-multi-loop-reference-decks/v1",
        "dimension": dimension,
        "matrix_gains": gains.tolist(),
        "pole_frequencies_hz": poles.tolist(),
        "branch_resistance_ohm": float(branch_resistance_ohm),
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "expected_matrix": "L_ij(s) = gain_ij / (1 + s/(2*pi*fp_ij))",
        "excitation_columns": excitation_columns,
        "decks": decks,
        "measurement_kind": "controlled_transfer_matrix",
        "measurement_scope": (
            "abstract N-port transfer-matrix reference only; does not validate "
            "physical loop-break placement, sequential neutralization, a stable "
            "all-loops-nulled base, Nyquist stability or hardware qualification"
        ),
        "simulation_performed": False,
    }


def run_coupled_multi_loop_reference_analysis(
    reference_decks: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance: float = 2e-7,
    elimination_order: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute N basis excitations and recover the known complex matrix in ngspice."""
    import json
    from .spice import run_ngspice

    if not isinstance(reference_decks, dict) or reference_decks.get("schema") != (
        "n2s.coupled-multi-loop-reference-decks/v1"
    ):
        raise ValueError("reference_decks must come from generate_coupled_multi_loop_reference_decks().")
    dimension = reference_decks.get("dimension")
    decks = reference_decks.get("decks")
    gains = np.asarray(reference_decks.get("matrix_gains"), dtype=np.float64)
    poles = np.asarray(reference_decks.get("pole_frequencies_hz"), dtype=np.float64)
    if (
        type(dimension) is not int or dimension < 2
        or not isinstance(decks, list) or len(decks) != dimension
        or any(not isinstance(deck, str) or not deck.strip() for deck in decks)
        or gains.shape != (dimension, dimension)
        or poles.shape != (dimension, dimension)
        or not np.all(np.isfinite(gains))
        or not np.all(np.isfinite(poles)) or np.any(poles <= 0)
    ):
        raise ValueError("Reference decks contain an inconsistent or invalid N-port matrix definition.")
    for name, value in {
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
    }.items():
        if isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    # Audit each generated deck's basis excitation before invoking the simulator.
    # The runner must not trust mutable metadata when the actual deck has been
    # swapped, duplicated, or changed to excite multiple ports.
    for column, deck_text in enumerate(decks):
        source_states: dict[str, str] = {}
        for raw_line in deck_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("*"):
                continue
            tokens = line.split()
            if tokens[0].casefold().startswith("vtest_"):
                if len(tokens) != 7 or tokens[3].casefold() != "dc" or tokens[5].casefold() != "ac":
                    raise ValueError(f"Excitation deck {column+1} contains a malformed test source.")
                reference = tokens[0].casefold()
                if reference in source_states:
                    raise ValueError(f"Excitation deck {column+1} contains duplicate test source {tokens[0]}.")
                try:
                    dc_value = float(tokens[4])
                    ac_value = float(tokens[6])
                except ValueError:
                    raise ValueError(f"Excitation deck {column+1} contains non-numeric test-source values.") from None
                if not math.isfinite(dc_value) or not math.isfinite(ac_value) or dc_value != 0.0:
                    raise ValueError(f"Excitation deck {column+1} must keep test sources at zero DC.")
                source_states[reference] = tokens[1].casefold() + "|" + tokens[2].casefold() + "|" + format(ac_value, ".16g")
        expected_states = {
            f"vtest_{index+1}": f"inj_{index+1}|0|{1.0 if index == column else 0.0:.16g}"
            for index in range(dimension)
        }
        if source_states != expected_states:
            raise ValueError(
                f"Excitation deck {column+1} does not contain exactly its declared unit-basis source state."
            )
        for row in range(dimension):
            if not any(
                line.strip().casefold().startswith(f"b_return_{row+1} ")
                for line in deck_text.splitlines()
            ):
                raise ValueError(f"Excitation deck {column+1} is missing returned port {row+1}.")
        # Validate the control/measurement contract separately from the
        # electrical-device inventory.
        control_lines = []
        in_control = False
        control_seen = False
        for raw_line in deck_text.splitlines():
            line = " ".join(raw_line.strip().split())
            folded = line.casefold()
            if folded == ".control":
                if control_seen:
                    raise ValueError(f"Excitation deck {column+1} has duplicate .control blocks.")
                control_seen = True
                in_control = True
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"Excitation deck {column+1} has unmatched .endc.")
                in_control = False
                continue
            if in_control and line:
                control_lines.append(folded)
        if in_control or not control_seen:
            raise ValueError(f"Excitation deck {column+1} has an unbalanced control block.")
        expected_control = [
            "set noaskquit",
            "set wr_singlescale",
            "op",
            "ac dec {} {} {}".format(
                reference_decks["points_per_decade"],
                float(reference_decks["frequency_range_hz"][0]),
                float(reference_decks["frequency_range_hz"][1]),
            ).casefold(),
            "wrdata coupled_return_matrix_ac.dat " + " ".join(
                f"v(ret_{row+1})" for row in range(dimension)
            ),
            "quit",
        ]
        if control_lines != expected_control:
            raise ValueError(
                f"Excitation deck {column+1} differs from its declared analysis command contract."
            )
        # Validate every controlled-source gain, passive pole branch and
        # returned-port equation against the declared matrix metadata.
        expected_device_lines: set[str] = set()
        branch_resistance = float(reference_decks.get("branch_resistance_ohm", 0.0))
        if not math.isfinite(branch_resistance) or branch_resistance <= 0.0:
            raise ValueError("Reference decks must declare a positive finite branch resistance.")
        capacitances = 1.0 / (2.0 * np.pi * branch_resistance * poles)
        for row in range(dimension):
            for source_column in range(dimension):
                expected_device_lines.add(
                    f"egain_{row+1}_{source_column+1} pre_{row+1}_{source_column+1} 0 "
                    f"inj_{source_column+1} 0 {float(gains[row, source_column]):.16g}".casefold()
                )
                expected_device_lines.add(
                    f"rpole_{row+1}_{source_column+1} pre_{row+1}_{source_column+1} "
                    f"branch_{row+1}_{source_column+1} {branch_resistance:.16g}".casefold()
                )
                expected_device_lines.add(
                    f"cpole_{row+1}_{source_column+1} branch_{row+1}_{source_column+1} 0 "
                    f"{float(capacitances[row, source_column]):.16g}".casefold()
                )
            expression = "+".join(
                f"v(branch_{row+1}_{source_column+1})"
                for source_column in range(dimension)
            )
            expected_device_lines.add(
                f"b_return_{row+1} ret_{row+1} 0 v = {{{expression}}}".casefold()
            )
        actual_device_lines: set[str] = set()
        in_control = False
        for raw_line in deck_text.splitlines():
            line = " ".join(raw_line.strip().split())
            folded = line.casefold()
            if not line or line.startswith("*"):
                continue
            if folded == ".control":
                if in_control:
                    raise ValueError(f"Excitation deck {column+1} has nested .control blocks.")
                in_control = True
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"Excitation deck {column+1} has unmatched .endc.")
                in_control = False
                continue
            if in_control or line.startswith("."):
                continue
            tokens = line.split()
            if tokens[0].casefold().startswith("vtest_"):
                continue
            actual_device_lines.add(line.casefold())
        if in_control:
            raise ValueError(f"Excitation deck {column+1} has an unterminated .control block.")
        if expected_device_lines != actual_device_lines:
            missing = sorted(expected_device_lines - actual_device_lines)
            unexpected = sorted(actual_device_lines - expected_device_lines)
            raise ValueError(
                f"Excitation deck {column+1} matrix branch/output topology differs "
                f"from its declared matrix (missing={missing[:3]}, unexpected={unexpected[:3]})."
            )

    names = tuple(f"loop_{index+1}" for index in range(dimension))
    order = names if elimination_order is None else elimination_order
    if (
        not isinstance(order, tuple) or len(order) != dimension
        or any(not isinstance(item, str) for item in order)
        or len(set(order)) != dimension or set(order) != set(names)
    ):
        raise ValueError("elimination_order must be a permutation of the generated loop names.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    measured_columns: list[np.ndarray] = []
    run_records: list[dict[str, Any]] = []
    frequency: np.ndarray | None = None
    for column, deck_text in enumerate(decks):
        run_dir = destination / f"excitation_{column+1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "coupled_multi_loop_reference.cir"
        deck_path.write_text(deck_text, encoding="utf-8")
        simulation = run_ngspice(deck_path, run_dir)
        if simulation.get("exit_code") != 0:
            raise RuntimeError(f"ngspice coupled N-port reference excitation {column+1} failed.")
        vector_names = tuple(f"return_{row+1}" for row in range(dimension))
        parsed = parse_ngspice_complex_ac_wrdata(
            run_dir / "coupled_return_matrix_ac.dat",
            vector_names=vector_names,
        )
        current_frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        if frequency is None:
            frequency = current_frequency
        elif frequency.shape != current_frequency.shape or not np.allclose(
            frequency, current_frequency, rtol=1e-10, atol=0.0
        ):
            raise ValueError("Coupled N-port excitation frequency grids must match.")
        measured_columns.append(np.column_stack([
            np.asarray(parsed["phasors"][name], dtype=np.complex128)
            for name in vector_names
        ]))
        run_records.append({
            "excitation_column": column,
            "excited_source": f"VTEST_{column+1}",
            "simulation": simulation,
            "data_file": str(run_dir / "coupled_return_matrix_ac.dat"),
        })

    assert frequency is not None
    measured = np.stack(measured_columns, axis=2)
    expected = gains[None, :, :] / (
        1.0 + 1j * 2.0 * np.pi * frequency[:, None, None] / (
            2.0 * np.pi * poles[None, :, :]
        )
    )
    if measured.shape != expected.shape:
        raise ValueError("Measured coupled N-port matrix has an unexpected shape.")
    errors = np.abs(measured - expected)
    maximum_absolute_error = float(np.max(errors))
    if not np.allclose(
        measured, expected, rtol=relative_tolerance, atol=absolute_tolerance
    ):
        raise RuntimeError(
            "ngspice coupled N-port matrix differs from analytical reference "
            f"(maximum absolute error {maximum_absolute_error:.6g})."
        )
    decomposition = decompose_multi_loop_return_ratio_matrix(
        frequency, measured, loop_names=names, elimination_order=order
    )
    report = {
        "schema": "n2s.coupled-multi-loop-reference-analysis/v1",
        "dimension": dimension,
        "frequency_hz": frequency.tolist(),
        "measured_matrix_real": measured.real.tolist(),
        "measured_matrix_imag": measured.imag.tolist(),
        "expected_matrix_real": expected.real.tolist(),
        "expected_matrix_imag": expected.imag.tolist(),
        "maximum_absolute_matrix_error": maximum_absolute_error,
        "relative_tolerance": float(relative_tolerance),
        "absolute_tolerance": float(absolute_tolerance),
        "matrix_shape": list(measured.shape),
        "excitation_runs": run_records,
        "schur_decomposition": decomposition,
        "measurement_kind": "controlled_transfer_matrix",
        "measurement_scope": (
            "ngspice-extracted N-port transfer matrix for an abstract controlled "
            "linear reference only; not a physical TIA return-ratio matrix, stable-"
            "base proof, sequential loop-break validation, Nyquist conclusion or "
            "hardware qualification"
        ),
        "simulation_performed": True,
        "reference_match": True,
        "tia_loop_gain_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
    }
    (destination / "coupled_multi_loop_reference_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def generate_coupled_two_loop_reference_decks(
    *,
    matrix_gains: tuple[tuple[float, float], tuple[float, float]] = (
        (2.0, 0.35), (-0.2, 1.5)
    ),
    pole_frequencies_hz: tuple[tuple[float, float], tuple[float, float]] = (
        (1e3, 5e3), (8e3, 2e4)
    ),
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 50,
    branch_resistance_ohm: float = 1e3,
) -> dict[str, Any]:
    """Generate two ngspice basis-excitation decks for a coupled 2x2 return map.

    Each deck excites exactly one injection port with 1 V AC while the other
    port receives 0 V AC. Four independent gain/RC branches implement
    L_ij(s) = gain_ij / (1 + s/(2*pi*fp_ij)); two behavioral summing sources
    form the returned port signals. The two measured output columns therefore
    reconstruct the complete complex transfer matrix L(s).

    This is an abstract linear multiport reference, not a physical op-amp
    topology or a universal loop-break recipe. Its purpose is to validate
    independent port excitation, ngspice phasor export, matrix assembly and
    the Schur/determinant bookkeeping against a known coupled system.
    """
    gains = np.asarray(matrix_gains, dtype=np.float64)
    poles = np.asarray(pole_frequencies_hz, dtype=np.float64)
    if gains.shape != (2, 2) or not np.all(np.isfinite(gains)):
        raise ValueError("matrix_gains must be a finite 2x2 matrix.")
    if poles.shape != (2, 2) or not np.all(np.isfinite(poles)) or np.any(poles <= 0):
        raise ValueError("pole_frequencies_hz must be a positive finite 2x2 matrix.")
    scalar_values = {
        "start_frequency_hz": start_frequency_hz,
        "stop_frequency_hz": stop_frequency_hz,
        "branch_resistance_ohm": branch_resistance_ohm,
    }
    for name, value in scalar_values.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if branch_resistance_ohm <= 0:
        raise ValueError("branch_resistance_ohm must be positive.")
    if not isinstance(points_per_decade, int) or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    capacitances = 1.0 / (2.0 * np.pi * branch_resistance_ohm * poles)

    def make_deck(excitation_column: int) -> str:
        lines = [
            "* N2S coupled two-loop linear multiport reference.",
            "* Abstract transfer matrix fixture; not a physical amplifier model.",
            ".option numdgt=15",
            "VTEST_1 inj_1 0 DC 0 AC {}".format(1 if excitation_column == 0 else 0),
            "VTEST_2 inj_2 0 DC 0 AC {}".format(1 if excitation_column == 1 else 0),
        ]
        for row in range(2):
            for column in range(2):
                gain = float(gains[row, column])
                capacitance = float(capacitances[row, column])
                lines.extend([
                    f"EGAIN_{row+1}_{column+1} pre_{row+1}_{column+1} 0 inj_{column+1} 0 {gain:.16g}",
                    f"RPOLE_{row+1}_{column+1} pre_{row+1}_{column+1} branch_{row+1}_{column+1} {branch_resistance_ohm:.16g}",
                    f"CPOLE_{row+1}_{column+1} branch_{row+1}_{column+1} 0 {capacitance:.16g}",
                ])
        for row in range(2):
            expression = (
                f"V(branch_{row+1}_1)+V(branch_{row+1}_2)"
            )
            lines.append(f"B_RETURN_{row+1} ret_{row+1} 0 V = {{{expression}}}")
        lines.extend([
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            "op",
            "ac dec {} {} {}".format(
                points_per_decade, start_frequency_hz, stop_frequency_hz
            ),
            f"wrdata coupled_return_matrix_ac.dat v(ret_1) v(ret_2)",
            "quit",
            ".endc",
            ".end",
            "",
        ])
        return "\n".join(lines)

    return {
        "schema": "n2s.coupled-two-loop-reference-decks/v1",
        "matrix_gains": gains.tolist(),
        "pole_frequencies_hz": poles.tolist(),
        "branch_resistance_ohm": float(branch_resistance_ohm),
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "expected_matrix": "L_ij(s) = gain_ij / (1 + s/(2*pi*fp_ij))",
        "excitation_columns": [
            {"column": 0, "sources": {"VTEST_1": "1 V AC", "VTEST_2": "0 V AC"}},
            {"column": 1, "sources": {"VTEST_1": "0 V AC", "VTEST_2": "1 V AC"}},
        ],
        "decks": [make_deck(0), make_deck(1)],
        "measurement_scope": (
            "abstract two-port return-map reference; not a physical loop-break "
            "method, amplifier model, topology validation or hardware stability proof"
        ),
        "simulation_performed": False,
    }


def run_coupled_two_loop_reference_analysis(
    reference_decks: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance: float = 2e-7,
) -> dict[str, Any]:
    """Run both basis excitations and recover a known coupled 2x2 matrix in ngspice."""
    import json
    from .spice import run_ngspice

    if not isinstance(reference_decks, dict) or reference_decks.get("schema") != (
        "n2s.coupled-two-loop-reference-decks/v1"
    ):
        raise ValueError("reference_decks must come from generate_coupled_two_loop_reference_decks().")
    decks = reference_decks.get("decks")
    if not isinstance(decks, list) or len(decks) != 2 or any(
        not isinstance(deck, str) or not deck.strip() for deck in decks
    ):
        raise ValueError("reference_decks must contain exactly two non-empty excitation decks.")
    tolerances = {
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
    }
    for name, value in tolerances.items():
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    measured_columns = []
    run_records = []
    for column, deck_text in enumerate(decks):
        run_dir = destination / f"excitation_{column + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "coupled_two_loop_reference.cir"
        deck_path.write_text(deck_text, encoding="utf-8")
        simulation = run_ngspice(deck_path, run_dir)
        if simulation.get("exit_code") != 0:
            raise RuntimeError(f"ngspice coupled reference excitation {column + 1} failed.")
        parsed = parse_ngspice_complex_ac_wrdata(
            run_dir / "coupled_return_matrix_ac.dat",
            vector_names=("return_1", "return_2"),
        )
        measured_columns.append(np.column_stack((
            np.asarray(parsed["phasors"]["return_1"], dtype=np.complex128),
            np.asarray(parsed["phasors"]["return_2"], dtype=np.complex128),
        )))
        if column == 0:
            frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        else:
            current_frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
            if frequency.shape != current_frequency.shape or not np.allclose(
                frequency, current_frequency, rtol=1e-10, atol=0.0
            ):
                raise ValueError("Coupled reference excitation frequency grids must match.")
        run_records.append({
            "excitation_column": column,
            "simulation": simulation,
            "data_file": str(run_dir / "coupled_return_matrix_ac.dat"),
        })

    measured = np.stack(measured_columns, axis=2)
    gains = np.asarray(reference_decks["matrix_gains"], dtype=np.float64)
    poles = np.asarray(reference_decks["pole_frequencies_hz"], dtype=np.float64)
    expected = gains[None, :, :] / (
        1.0 + 1j * frequency[:, None, None] / poles[None, :, :]
    )
    if measured.shape != expected.shape:
        raise ValueError("Measured coupled matrix has an unexpected shape.")
    absolute_error = np.abs(measured - expected)
    maximum_absolute_error = float(np.max(absolute_error))
    if not np.allclose(
        measured, expected, rtol=relative_tolerance, atol=absolute_tolerance
    ):
        raise RuntimeError(
            "ngspice coupled return matrix does not match its analytical reference "
            f"(maximum absolute error {maximum_absolute_error:.6g})."
        )

    decomposition = decompose_two_loop_return_ratio_matrix(frequency, measured)
    report = {
        "schema": "n2s.coupled-two-loop-reference-analysis/v1",
        "frequency_hz": frequency.tolist(),
        "measured_matrix_real": measured.real.tolist(),
        "measured_matrix_imag": measured.imag.tolist(),
        "expected_matrix_real": expected.real.tolist(),
        "expected_matrix_imag": expected.imag.tolist(),
        "maximum_absolute_matrix_error": maximum_absolute_error,
        "relative_tolerance": float(relative_tolerance),
        "absolute_tolerance": float(absolute_tolerance),
        "matrix_shape": list(measured.shape),
        "excitation_runs": run_records,
        "schur_decomposition": {
            "maximum_determinant_identity_error": decomposition[
                "maximum_determinant_identity_error"
            ],
            "loop_elimination_order": decomposition["loop_elimination_order"],
        },
        "measurement_scope": (
            "ngspice-extracted transfer matrix for the supplied abstract linear "
            "reference only; no physical TIA loop-break validation, stable-base "
            "proof, Nyquist stability conclusion or hardware qualification"
        ),
        "simulation_performed": True,
        "reference_match": True,
    }
    (destination / "coupled_two_loop_reference_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
