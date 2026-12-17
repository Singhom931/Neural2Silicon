"""Geometry-encoded fixed-weight PCB crossbar prototype.

This is an analytical copper-trace feasibility model, not a routed PCB.
It maps signed matrix weights to differential copper conductances, selects
serpentine trace dimensions, estimates fabrication quantization error, and
emits a first-order ngspice deck for electrical validation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .pcb_frontend import generate_nonideal_frontend_spice_deck

import numpy as np


_COPPER_RESISTIVITY_20C_OHM_M = 1.724e-8
_COPPER_TEMPERATURE_COEFFICIENT = 0.00393


def copper_via_barrel_resistance_ohm(
    board_thickness_mm: float,
    finished_hole_diameter_mm: float,
    plating_thickness_um: float,
    *,
    temperature_c: float = 20.0,
    resistivity_20c_ohm_m: float = _COPPER_RESISTIVITY_20C_OHM_M,
) -> float:
    """Return DC resistance of a plated through-hole barrel.

    The barrel is approximated as a uniform cylindrical copper shell. The
    copper cross-section is the exact annular area from the finished hole
    diameter and radial plating thickness. This excludes pad spreading,
    current crowding, surface finish and layer-transition contact effects.
    """
    values = {
        "board_thickness_mm": board_thickness_mm,
        "finished_hole_diameter_mm": finished_hole_diameter_mm,
        "plating_thickness_um": plating_thickness_um,
        "temperature_c": temperature_c,
        "resistivity_20c_ohm_m": resistivity_20c_ohm_m,
    }
    for name, value in values.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if board_thickness_mm <= 0 or finished_hole_diameter_mm <= 0 or plating_thickness_um <= 0:
        raise ValueError("Board thickness, finished hole diameter and plating thickness must be positive.")
    if resistivity_20c_ohm_m <= 0:
        raise ValueError("Copper resistivity must be positive.")
    temperature_factor = 1.0 + _COPPER_TEMPERATURE_COEFFICIENT * (temperature_c - 20.0)
    if temperature_factor <= 0:
        raise ValueError("Temperature is outside the supported linear copper model.")

    hole_radius_m = finished_hole_diameter_mm * 0.5e-3
    plating_m = plating_thickness_um * 1e-6
    outer_radius_m = hole_radius_m + plating_m
    copper_area_m2 = math.pi * (outer_radius_m**2 - hole_radius_m**2)
    resistivity = resistivity_20c_ohm_m * temperature_factor
    return resistivity * (board_thickness_mm * 1e-3) / copper_area_m2


def copper_trace_resistance_ohm(
    length_mm: float,
    width_mm: float,
    thickness_um: float,
    *,
    temperature_c: float = 20.0,
    resistivity_20c_ohm_m: float = _COPPER_RESISTIVITY_20C_OHM_M,
) -> float:
    """Return DC resistance of a uniform copper trace using the bulk model."""
    values = {
        "length_mm": length_mm,
        "width_mm": width_mm,
        "thickness_um": thickness_um,
        "temperature_c": temperature_c,
        "resistivity_20c_ohm_m": resistivity_20c_ohm_m,
    }
    for name, value in values.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if length_mm <= 0 or width_mm <= 0 or thickness_um <= 0:
        raise ValueError("Trace length, width and copper thickness must be positive.")
    if resistivity_20c_ohm_m <= 0:
        raise ValueError("Copper resistivity must be positive.")
    temperature_factor = 1.0 + _COPPER_TEMPERATURE_COEFFICIENT * (
        temperature_c - 20.0
    )
    if temperature_factor <= 0:
        raise ValueError("Temperature is outside the supported linear copper model.")
    resistivity = resistivity_20c_ohm_m * temperature_factor
    length_m = length_mm * 1e-3
    width_m = width_mm * 1e-3
    thickness_m = thickness_um * 1e-6
    return resistivity * length_m / (width_m * thickness_m)


def required_copper_length_mm(
    resistance_ohm: float,
    width_mm: float,
    thickness_um: float,
    *,
    temperature_c: float = 20.0,
) -> float:
    """Invert the bulk copper resistance equation for trace length."""
    if not math.isfinite(float(resistance_ohm)) or resistance_ohm <= 0:
        raise ValueError("resistance_ohm must be finite and positive.")
    unit_resistance = copper_trace_resistance_ohm(
        1.0, width_mm, thickness_um, temperature_c=temperature_c
    )
    return resistance_ohm / unit_resistance


def max_serpentine_length_mm(
    width_mm: float,
    *,
    cell_width_mm: float = 25.0,
    cell_height_mm: float = 25.0,
    spacing_mm: float = 0.15,
    edge_clearance_mm: float = 1.0,
) -> float:
    """Return the maximum Manhattan centreline length routable in a cell.

    A route with N horizontal runs contains N straight spans and N-1
    vertical transitions. Both dimensions use trace-centreline bounds, so
    the result matches the geometric capacity enforced by the router.
    """
    values = (width_mm, cell_width_mm, cell_height_mm, spacing_mm, edge_clearance_mm)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Serpentine dimensions must be finite.")
    if cell_width_mm <= 0 or cell_height_mm <= 0:
        raise ValueError("Cell dimensions must be positive.")
    if width_mm <= 0 or spacing_mm < 0 or edge_clearance_mm < 0:
        raise ValueError("Trace width must be positive; spacing and clearance cannot be negative.")
    straight = cell_width_mm - 2.0 * edge_clearance_mm - width_mm
    usable_height = cell_height_mm - 2.0 * edge_clearance_mm - width_mm
    if straight <= 0 or usable_height < 0:
        raise ValueError("Cell dimensions are too small for the trace width and edge clearance.")
    pitch = width_mm + spacing_mm
    runs = int(math.floor(usable_height / pitch + 1e-10)) + 1
    return runs * straight + max(0, runs - 1) * pitch


def _width_candidates(min_width_mm: float, max_width_mm: float, grid_mm: float) -> list[float]:
    if min_width_mm <= 0 or max_width_mm < min_width_mm or grid_mm <= 0:
        raise ValueError("Invalid trace-width range or grid.")
    count = int(math.floor((max_width_mm - min_width_mm) / grid_mm + 1e-9))
    values = [round(min_width_mm + index * grid_mm, 6) for index in range(count + 1)]
    if not math.isclose(values[-1], max_width_mm, abs_tol=1e-8):
        values.append(float(max_width_mm))
    return sorted(set(values), reverse=True)


def solve_copper_trace_geometry(
    resistance_ohm: float,
    *,
    copper_thickness_um: float = 35.0,
    cell_width_mm: float = 25.0,
    cell_height_mm: float = 25.0,
    min_width_mm: float = 0.15,
    max_width_mm: float = 0.50,
    width_grid_mm: float = 0.025,
    spacing_mm: float = 0.15,
    edge_clearance_mm: float = 1.0,
    length_grid_mm: float = 0.1,
    temperature_c: float = 20.0,
) -> dict[str, Any]:
    """Choose the widest manufacturable trace that fits the target resistance.

    Copper thickness is a layer-level stackup property. It is deliberately
    shared by every trace in this prototype; ordinary PCB fabrication does
    not independently set copper thickness for each trace.
    """
    if not math.isfinite(float(length_grid_mm)) or length_grid_mm <= 0:
        raise ValueError("length_grid_mm must be finite and positive.")
    candidates = _width_candidates(min_width_mm, max_width_mm, width_grid_mm)
    rejected: list[dict[str, float]] = []
    for width in candidates:
        required = required_copper_length_mm(
            resistance_ohm, width, copper_thickness_um, temperature_c=temperature_c
        )
        # The caller passes the actual per-polarity lane width. The
        # differential pair has already been split by the matrix encoder;
        # halving this dimension again would double-count that separation.
        capacity = max_serpentine_length_mm(
            width,
            cell_width_mm=cell_width_mm,
            cell_height_mm=cell_height_mm,
            spacing_mm=spacing_mm,
            edge_clearance_mm=edge_clearance_mm,
        )
        if required > capacity:
            rejected.append({"width_mm": width, "required_length_mm": required, "capacity_mm": capacity})
            continue
        fabricated_length = max(length_grid_mm, round(required / length_grid_mm) * length_grid_mm)
        if fabricated_length > capacity + 1e-9:
            rejected.append({
                "width_mm": width,
                "required_length_mm": required,
                "capacity_mm": capacity,
            })
            continue
        actual_resistance = copper_trace_resistance_ohm(
            fabricated_length, width, copper_thickness_um, temperature_c=temperature_c
        )
        return {
            "shape": "serpentine",
            "target_resistance_ohm": float(resistance_ohm),
            "actual_resistance_ohm": float(actual_resistance),
            "width_mm": float(width),
            "target_length_mm": float(required),
            "fabricated_length_mm": float(fabricated_length),
            "length_grid_mm": float(length_grid_mm),
            "copper_thickness_um": float(copper_thickness_um),
            "temperature_c": float(temperature_c),
            "cell_width_mm": float(cell_width_mm),
            "cell_height_mm": float(cell_height_mm),
            "spacing_mm": float(spacing_mm),
            "edge_clearance_mm": float(edge_clearance_mm),
            "estimated_capacity_mm": float(capacity),
            "length_quantization_error_ohm": float(actual_resistance - resistance_ohm),
            "geometry_model": "bulk_copper_dc_plus_serpentine_packing_estimate",
            "manufacturing_status": "analytical_only_not_drc_checked",
        }
    best = rejected[-1] if rejected else None
    detail = (
        f" Best tested width {best['width_mm']:.3f} mm needs "
        f"{best['required_length_mm']:.1f} mm, exceeding its estimated "
        f"{best['capacity_mm']:.1f} mm cell capacity."
        if best else ""
    )
    raise ValueError(
        f"Target resistance {resistance_ohm:g} ohm cannot fit the configured "
        f"{cell_width_mm:g} x {cell_height_mm:g} mm copper cell.{detail}"
    )


def encode_fixed_weight_matrix(
    weights: np.ndarray,
    *,
    copper_thickness_um: float = 35.0,
    min_resistance_ohm: float = 0.15,
    max_resistance_ohm: float = 1.5,
    cell_width_mm: float = 25.0,
    cell_height_mm: float = 25.0,
    min_width_mm: float = 0.15,
    max_width_mm: float = 0.50,
    width_grid_mm: float = 0.025,
    spacing_mm: float = 0.15,
    length_grid_mm: float = 0.1,
    temperature_c: float = 20.0,
) -> dict[str, Any]:
    """Map a 2-D signed weight matrix to fixed differential copper traces."""
    matrix = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size:
        raise ValueError("weights must be a non-empty 2-D matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("weights must contain only finite values.")
    if not math.isfinite(min_resistance_ohm) or not math.isfinite(max_resistance_ohm):
        raise ValueError("Resistance limits must be finite.")
    if min_resistance_ohm <= 0 or max_resistance_ohm <= min_resistance_ohm:
        raise ValueError("Require 0 < min_resistance_ohm < max_resistance_ohm.")

    g_min = 1.0 / max_resistance_ohm
    g_max = 1.0 / min_resistance_ohm
    max_abs_weight = float(np.max(np.abs(matrix)))
    conductance_scale = (g_max - g_min) / max_abs_weight if max_abs_weight else 1.0
    # Reserve two non-overlapping side-by-side lanes per signed weight:
    # one for positive conductance and one for negative conductance.
    trace_lane_width_mm = (cell_width_mm - spacing_mm) / 2.0
    if trace_lane_width_mm <= 0:
        raise ValueError("cell_width_mm must exceed spacing_mm for differential trace lanes.")

    cells: list[dict[str, Any]] = []
    reconstructed = np.zeros_like(matrix)
    for output_index in range(matrix.shape[0]):
        for input_index in range(matrix.shape[1]):
            weight = float(matrix[output_index, input_index])
            g_positive = g_min + max(weight, 0.0) * conductance_scale
            g_negative = g_min + max(-weight, 0.0) * conductance_scale
            if g_positive > g_max * (1.0 + 1e-10) or g_negative > g_max * (1.0 + 1e-10):
                raise ValueError("Weight exceeds the configured conductance range.")
            positive = solve_copper_trace_geometry(
                1.0 / g_positive,
                copper_thickness_um=copper_thickness_um,
                cell_width_mm=trace_lane_width_mm,
                cell_height_mm=cell_height_mm,
                min_width_mm=min_width_mm,
                max_width_mm=max_width_mm,
                width_grid_mm=width_grid_mm,
                spacing_mm=spacing_mm,
                length_grid_mm=length_grid_mm,
                temperature_c=temperature_c,
            )
            negative = solve_copper_trace_geometry(
                1.0 / g_negative,
                copper_thickness_um=copper_thickness_um,
                cell_width_mm=trace_lane_width_mm,
                cell_height_mm=cell_height_mm,
                min_width_mm=min_width_mm,
                max_width_mm=max_width_mm,
                width_grid_mm=width_grid_mm,
                spacing_mm=spacing_mm,
                length_grid_mm=length_grid_mm,
                temperature_c=temperature_c,
            )
            actual_g_positive = 1.0 / positive["actual_resistance_ohm"]
            actual_g_negative = 1.0 / negative["actual_resistance_ohm"]
            actual_weight = (actual_g_positive - actual_g_negative) / conductance_scale
            reconstructed[output_index, input_index] = actual_weight
            cells.append({
                "output_index": output_index,
                "input_index": input_index,
                "target_weight": weight,
                "reconstructed_weight": float(actual_weight),
                "weight_error": float(actual_weight - weight),
                "positive": positive,
                "negative": negative,
            })

    errors = reconstructed - matrix
    return {
        "schema": "n2s.pcb-copper-weight-encoding/v1",
        "backend": "fixed_differential_copper_trace_matrix",
        "matrix_shape": list(matrix.shape),
        "weight_count": int(matrix.size),
        "physical_trace_count": int(matrix.size * 2),
        "encoding": "G_positive - G_negative, with common-mode minimum conductance",
        "copper_material": "bulk_copper",
        "copper_resistivity_20c_ohm_m": _COPPER_RESISTIVITY_20C_OHM_M,
        "copper_temperature_coefficient_per_c": _COPPER_TEMPERATURE_COEFFICIENT,
        "copper_thickness_um": float(copper_thickness_um),
        "copper_thickness_scope": "uniform_per_copper_layer_not_per_trace",
        "min_resistance_ohm": float(min_resistance_ohm),
        "max_resistance_ohm": float(max_resistance_ohm),
        "g_min_siemens": float(g_min),
        "g_max_siemens": float(g_max),
        "conductance_scale_siemens_per_weight": float(conductance_scale),
        "cell_size_mm": [float(cell_width_mm), float(cell_height_mm)],
        "differential_trace_lane_width_mm": float(trace_lane_width_mm),
        "differential_trace_lane_layout": "positive and negative paths assigned separate side-by-side half-width lanes",
        "width_range_mm": [float(min_width_mm), float(max_width_mm)],
        "width_grid_mm": float(width_grid_mm),
        "spacing_mm": float(spacing_mm),
        "length_grid_mm": float(length_grid_mm),
        "temperature_c": float(temperature_c),
        "target_weights": matrix.tolist(),
        "reconstructed_weights_after_length_quantization": reconstructed.tolist(),
        "max_abs_weight_error": float(np.max(np.abs(errors))),
        "rmse_weight_error": float(np.sqrt(np.mean(np.square(errors)))),
        "cells": cells,
        "limitations": [
            "The resistor centerline paths are exported separately; they are not a connected crossbar or a field-solver result.",
            "Copper thickness is selected per PCB copper layer, not independently per trace.",
            "The route preview contains isolated resistor centerlines only; no buses, pads, vias, Gerber, drill, DRC or fabrication signoff.",
            "Crossbar loading, via resistance, skin effect, parasitic capacitance, mutual coupling, amplifier offsets and thermal gradients are not yet modelled.",
            "Copper trace resistance is low; the prototype uses a deliberately low-ohm conductance range and requires a low-voltage, current-aware analog front end.",
            "A passive copper matrix alone does not implement nonlinear Transformer operations.",
        ],
    }


def calculate_electrical_budget(
    design: dict[str, Any],
    input_vector: np.ndarray,
    *,
    input_voltage_scale_v: float = 1e-3,
    transimpedance_ohm: float = 10.0,
) -> dict[str, Any]:
    """Estimate DC input currents, trace dissipation and TIA output levels."""
    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    rows, columns = design["matrix_shape"]
    if vector.size != columns or not np.all(np.isfinite(vector)):
        raise ValueError(f"input_vector must contain {columns} finite values.")
    if not math.isfinite(input_voltage_scale_v) or input_voltage_scale_v <= 0:
        raise ValueError("input_voltage_scale_v must be finite and positive.")
    if not math.isfinite(transimpedance_ohm) or transimpedance_ohm <= 0:
        raise ValueError("transimpedance_ohm must be finite and positive.")

    conductance_positive = np.zeros((rows, columns), dtype=np.float64)
    conductance_negative = np.zeros((rows, columns), dtype=np.float64)
    for cell in design["cells"]:
        i, j = cell["output_index"], cell["input_index"]
        conductance_positive[i, j] = 1.0 / cell["positive"]["actual_resistance_ohm"]
        conductance_negative[i, j] = 1.0 / cell["negative"]["actual_resistance_ohm"]

    input_volts = input_voltage_scale_v * vector
    trace_current_positive = conductance_positive * input_volts[np.newaxis, :]
    trace_current_negative = conductance_negative * input_volts[np.newaxis, :]
    input_current = np.sum(trace_current_positive + trace_current_negative, axis=0)
    trace_power = np.square(input_volts[np.newaxis, :]) * (
        conductance_positive + conductance_negative
    )
    output_current = np.sum(
        (conductance_positive - conductance_negative) * input_volts[np.newaxis, :],
        axis=1,
    )
    output_volts = transimpedance_ohm * output_current
    return {
        "input_voltage_v": input_volts.tolist(),
        "input_driver_current_a": input_current.tolist(),
        "max_abs_input_driver_current_a": float(np.max(np.abs(input_current))),
        "positive_trace_current_a": trace_current_positive.tolist(),
        "negative_trace_current_a": trace_current_negative.tolist(),
        "max_abs_trace_current_a": float(max(
            np.max(np.abs(trace_current_positive)),
            np.max(np.abs(trace_current_negative)),
        )),
        "trace_dissipation_w": trace_power.tolist(),
        "total_copper_trace_dissipation_w": float(np.sum(trace_power)),
        "output_current_a": output_current.tolist(),
        "output_voltage_v": output_volts.tolist(),
        "max_abs_output_voltage_v": float(np.max(np.abs(output_volts))),
        "assumptions": [
            "DC operation with ideal input voltage sources.",
            "Output summing nodes are ideal virtual grounds.",
            "Trace resistance uses bulk copper at the configured temperature.",
            "No connector, via, bus, contact, amplifier or parasitic resistance is included.",
        ],
    }



def sweep_analog_operating_points(
    design: dict[str, Any],
    *,
    input_peak: float = 1.0,
    input_voltage_scales_v: tuple[float, ...] = (1e-3, 1e-4),
    feedback_resistances_ohm: tuple[float, ...] = (10.0, 100.0),
    feedback_capacitance_f: float = 1e-12,
    temperature_k: float = 300.0,
) -> dict[str, Any]:
    """Compare input scaling and TIA feedback resistance for a copper matrix.

    This is a worst-case, ideal-virtual-ground DC envelope plus feedback
    resistor Johnson noise and a passive Rf-Cf corner. The RC corner is not
    an op-amp closed-loop bandwidth or stability prediction.
    """
    rows, columns = map(int, design["matrix_shape"])
    if rows <= 0 or columns <= 0:
        raise ValueError("design matrix dimensions must be positive.")
    if not math.isfinite(float(input_peak)) or input_peak <= 0:
        raise ValueError("input_peak must be finite and positive.")
    if not math.isfinite(float(temperature_k)) or temperature_k <= 0:
        raise ValueError("temperature_k must be finite and positive.")
    if not math.isfinite(float(feedback_capacitance_f)) or feedback_capacitance_f < 0:
        raise ValueError("feedback_capacitance_f must be finite and non-negative.")
    if not input_voltage_scales_v or not feedback_resistances_ohm:
        raise ValueError("At least one input scale and feedback resistance are required.")
    for value in input_voltage_scales_v:
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError("input voltage scales must be finite and positive.")
    for value in feedback_resistances_ohm:
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError("feedback resistances must be finite and positive.")

    conductance_positive = np.zeros((rows, columns), dtype=np.float64)
    conductance_negative = np.zeros((rows, columns), dtype=np.float64)
    seen: set[tuple[int, int]] = set()
    for cell in design["cells"]:
        i, j = int(cell["output_index"]), int(cell["input_index"])
        if not (0 <= i < rows and 0 <= j < columns) or (i, j) in seen:
            raise ValueError("design contains an invalid or duplicate matrix cell.")
        seen.add((i, j))
        rp = float(cell["positive"]["actual_resistance_ohm"])
        rn = float(cell["negative"]["actual_resistance_ohm"])
        if not math.isfinite(rp) or not math.isfinite(rn) or rp <= 0 or rn <= 0:
            raise ValueError("matrix cell resistances must be finite and positive.")
        conductance_positive[i, j] = 1.0 / rp
        conductance_negative[i, j] = 1.0 / rn
    if len(seen) != rows * columns:
        raise ValueError("design does not contain every matrix cell.")

    max_column_conductance = float(np.max(np.sum(
        conductance_positive + conductance_negative, axis=0
    )))
    max_branch_conductance = float(max(
        np.max(np.sum(conductance_positive, axis=1)),
        np.max(np.sum(conductance_negative, axis=1)),
    ))
    max_trace_conductance = float(max(
        np.max(conductance_positive), np.max(conductance_negative)
    ))
    max_differential_row_conductance = float(np.max(np.sum(
        np.abs(conductance_positive - conductance_negative), axis=1
    )))
    total_conductance = float(np.sum(conductance_positive + conductance_negative))
    boltzmann = 1.380649e-23
    operating_points = []
    for input_scale in input_voltage_scales_v:
        source_voltage_peak = float(input_scale) * float(input_peak)
        source_current = source_voltage_peak * max_column_conductance
        branch_current = source_voltage_peak * max_branch_conductance
        trace_current = source_voltage_peak * max_trace_conductance
        differential_current = source_voltage_peak * max_differential_row_conductance
        copper_power = source_voltage_peak ** 2 * total_conductance
        for feedback_resistance in feedback_resistances_ohm:
            rf = float(feedback_resistance)
            operating_points.append({
                "input_voltage_scale_v_per_unit": float(input_scale),
                "input_peak_normalized": float(input_peak),
                "feedback_resistance_ohm": rf,
                "max_input_driver_current_a": source_current,
                "max_tia_branch_current_a": branch_current,
                "max_individual_copper_trace_current_a": trace_current,
                "max_differential_row_current_a": differential_current,
                "max_differential_output_voltage_bound_v": rf * differential_current,
                "total_copper_dissipation_w": copper_power,
                "feedback_resistor_thermal_noise_v_per_sqrt_hz": math.sqrt(
                    4.0 * boltzmann * float(temperature_k) * rf
                ),
                "feedback_rf_cf_corner_hz": (
                    1.0 / (2.0 * math.pi * rf * feedback_capacitance_f)
                    if feedback_capacitance_f > 0 else None
                ),
            })

    return {
        "schema": "n2s.pcb-copper-analog-operating-envelope/v1",
        "method": "worst_case_independent_input_bounds_with_ideal_virtual_ground_summing_nodes",
        "temperature_k": float(temperature_k),
        "feedback_capacitance_f": float(feedback_capacitance_f),
        "matrix_shape": [rows, columns],
        "assumptions": [
            "Each normalized input may independently reach either polarity at input_peak.",
            "Input drivers are ideal voltage sources; no source, bus, via or contact resistance is included.",
            "TIA summing nodes are ideal virtual grounds; amplifier input and output limits are not modeled.",
            "The feedback resistor noise is Johnson noise only; amplifier and resistor excess noise are omitted.",
            "The Rf-Cf corner is a passive feedback-network reference, not closed-loop bandwidth or phase margin.",
            "No transient, slew, saturation, thermal-gradient or electromagnetic-parasitic simulation is performed.",
        ],
        "operating_points": operating_points,
    }


def generate_matrix_spice_deck(
    design: dict[str, Any],
    input_vector: np.ndarray,
    *,
    input_voltage_scale_v: float = 1e-3,
    transimpedance_ohm: float = 10.0,
) -> tuple[str, dict[str, Any]]:
    """Generate a first-order differential-resistor matrix ngspice deck."""
    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    rows, columns = design["matrix_shape"]
    if vector.size != columns:
        raise ValueError(f"input_vector has {vector.size} values; expected {columns}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("input_vector must contain only finite values.")
    if not math.isfinite(input_voltage_scale_v) or input_voltage_scale_v <= 0:
        raise ValueError("input_voltage_scale_v must be finite and positive.")
    if not math.isfinite(transimpedance_ohm) or transimpedance_ohm <= 0:
        raise ValueError("transimpedance_ohm must be finite and positive.")

    lines = [
        "* Neural2Silicon fixed-weight PCB copper crossbar prototype.",
        "* Copper traces are represented by their geometry-derived DC resistances.",
        "* Input sources, virtual-ground clamps and TIAs are ideal first-order models.",
        "* This deck does not include PCB field extraction or amplifier macromodels.",
        ".option numdgt=12",
        ".temp 20",
        "",
    ]
    for index, value in enumerate(vector):
        lines.append(f"V_IN_{index} in_{index} 0 DC {input_voltage_scale_v * value:.12g}")
    for row in range(rows):
        lines.extend([
            f"V_SUM_P_{row} sum_p_{row} 0 DC 0",
            f"V_SUM_N_{row} sum_n_{row} 0 DC 0",
        ])
    cell_by_index = {
        (cell["output_index"], cell["input_index"]): cell for cell in design["cells"]
    }
    for output_index in range(rows):
        for input_index in range(columns):
            cell = cell_by_index[(output_index, input_index)]
            positive_r = cell["positive"]["actual_resistance_ohm"]
            negative_r = cell["negative"]["actual_resistance_ohm"]
            lines.append(
                f"R_P_{output_index}_{input_index} in_{input_index} "
                f"sum_p_{output_index} {positive_r:.12g}"
            )
            lines.append(
                f"R_N_{output_index}_{input_index} in_{input_index} "
                f"sum_n_{output_index} {negative_r:.12g}"
            )
        lines.append(
            f"B_OUT_{output_index} out_{output_index} 0 "
            f"V = {{{transimpedance_ohm:.12g} * "
            f"(I(V_SUM_P_{output_index}) - I(V_SUM_N_{output_index}))}}"
        )
    lines.extend(["", ".control", "set noaskquit", "op"])
    for output_index in range(rows):
        lines.append(f"print v(out_{output_index})")
    lines.extend(["quit", ".endc", ".end", ""])

    actual_weights = np.asarray(
        design["reconstructed_weights_after_length_quantization"], dtype=np.float64
    )
    scale = float(design["conductance_scale_siemens_per_weight"])
    expected = (
        transimpedance_ohm
        * input_voltage_scale_v
        * scale
        * (actual_weights @ vector)
    )
    ideal = (
        transimpedance_ohm
        * input_voltage_scale_v
        * scale
        * (np.asarray(design["target_weights"], dtype=np.float64) @ vector)
    )
    budget = calculate_electrical_budget(
        design, vector,
        input_voltage_scale_v=input_voltage_scale_v,
        transimpedance_ohm=transimpedance_ohm,
    )
    return "\n".join(lines), {
        "input_vector": vector.tolist(),
        "input_voltage_scale_v": float(input_voltage_scale_v),
        "transimpedance_ohm": float(transimpedance_ohm),
        "expected_output_volts_from_quantized_geometry": expected.tolist(),
        "ideal_output_volts_from_target_weights": ideal.tolist(),
        "max_abs_output_error_volts": float(np.max(np.abs(expected - ideal))),
        "electrical_budget": budget,
        "simulation_performed": False,
    }


def geometry_preview_svg(design: dict[str, Any]) -> str:
    """Create a schematic weight/geometry summary; not a fabrication layout."""
    rows, columns = design["matrix_shape"]
    cell_w, cell_h = 260, 104
    margin = 24
    width = margin * 2 + columns * cell_w
    height = margin * 2 + rows * cell_h
    cell_lookup = {
        (cell["output_index"], cell["input_index"]): cell for cell in design["cells"]
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="18" font-family="sans-serif" font-size="13" fill="#111">GENN copper geometry summary — schematic, not PCB artwork</text>',
    ]
    for row in range(rows):
        for col in range(columns):
            cell = cell_lookup[(row, col)]
            x = margin + col * cell_w
            y = margin + 20 + row * cell_h
            p = cell["positive"]
            n = cell["negative"]
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 10}" height="{cell_h - 8}" '
                'fill="#f7f8fa" stroke="#87909c" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{x + 10}" y="{y + 19}" font-family="sans-serif" font-size="12" fill="#111">'
                f'W[{row},{col}] = {cell["target_weight"]:.5g}</text>'
            )
            parts.append(
                f'<text x="{x + 10}" y="{y + 39}" font-family="sans-serif" font-size="10" fill="#155e75">'
                f'P: {p["fabricated_length_mm"]:.1f} mm × {p["width_mm"]:.3f} mm, '
                f'{p["actual_resistance_ohm"]:.4g} Ω</text>'
            )
            parts.append(
                f'<text x="{x + 10}" y="{y + 57}" font-family="sans-serif" font-size="10" fill="#9a3412">'
                f'N: {n["fabricated_length_mm"]:.1f} mm × {n["width_mm"]:.3f} mm, '
                f'{n["actual_resistance_ohm"]:.4g} Ω</text>'
            )
            parts.append(
                f'<text x="{x + 10}" y="{y + 77}" font-family="sans-serif" font-size="10" fill="#555">'
                f'error: {cell["weight_error"]:+.3g}</text>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def build_copper_electrical_topology(design: dict[str, Any]) -> dict[str, Any]:
    """Describe the resistor-separated logical network encoded by copper paths.

    KiCad currently exports the physical copper geometry as one net. This
    report preserves the intended circuit abstraction: every serpentine is
    a finite-resistance element between one input column and one differential
    output row. It is the machine-readable bridge between geometry and SPICE.
    """
    rows, columns = map(int, design["matrix_shape"])
    if rows <= 0 or columns <= 0:
        raise ValueError("The copper matrix must have positive dimensions.")

    expected = {(row, col) for row in range(rows) for col in range(columns)}
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for cell in design["cells"]:
        key = (int(cell["output_index"]), int(cell["input_index"]))
        if key not in expected or key in cells:
            raise ValueError(f"Invalid or duplicate copper matrix cell: {key!r}")
        cells[key] = cell
    if set(cells) != expected:
        raise ValueError("Copper matrix cells do not cover the complete matrix.")

    elements: list[dict[str, Any]] = []
    for row in range(rows):
        for col in range(columns):
            cell = cells[(row, col)]
            for polarity, prefix, output_prefix in (
                ("positive", "P", "SUM_P"),
                ("negative", "N", "SUM_N"),
            ):
                trace = cell[polarity]
                resistance = float(trace["actual_resistance_ohm"])
                width = float(trace["width_mm"])
                length = float(trace["fabricated_length_mm"])
                if not all(math.isfinite(v) and v > 0 for v in (resistance, width, length)):
                    raise ValueError(f"Invalid {polarity} copper element at row {row}, column {col}.")
                elements.append({
                    "reference": f"R_{prefix}_{row}_{col}",
                    "route_id": f"R{row}_C{col}_{prefix}",
                    "polarity": polarity,
                    "output_index": row,
                    "input_index": col,
                    "terminal_a": f"VIN_{col}",
                    "terminal_b": f"{output_prefix}_{row}",
                    "resistance_ohm": resistance,
                    "trace": {
                        "width_mm": width,
                        "centerline_length_mm": length,
                        "copper_thickness_um": float(design["copper_thickness_um"]),
                        "temperature_c": float(trace["temperature_c"]),
                    },
                })

    input_nodes = [
        {"name": f"VIN_{col}", "kind": "input_column", "index": col}
        for col in range(columns)
    ]
    output_nodes = [
        {"name": f"SUM_{polarity}_{row}", "kind": "differential_output_row",
         "polarity": polarity, "index": row}
        for row in range(rows) for polarity in ("P", "N")
    ]
    references = [element["reference"] for element in elements]
    if len(references) != len(set(references)) or len(elements) != 2 * rows * columns:
        raise ValueError("Copper electrical topology contains duplicate or missing resistors.")

    return {
        "schema": "n2s.pcb-copper-electrical-topology/v1",
        "matrix_shape": [rows, columns],
        "logical_node_count": len(input_nodes) + len(output_nodes),
        "resistor_element_count": len(elements),
        "input_node_count": len(input_nodes),
        "differential_output_node_count": len(output_nodes),
        "nodes": input_nodes + output_nodes,
        "elements": elements,
        "validation": {
            "all_matrix_cells_have_positive_and_negative_elements": True,
            "all_resistor_references_are_unique": True,
            "all_elements_connect_an_input_to_the_matching_output_row": True,
        },
        "kicad_board_relationship": {
            "board_net_count": 1,
            "board_net_name": "COPPER_MATRIX",
            "equivalent_to_this_resistor_separated_netlist": False,
            "note": (
                "The KiCad file currently represents the copper geometry as one "
                "connected net; this topology report and matrix.spice preserve "
                "the finite-resistance circuit abstraction."
            ),
        },
    }


def write_pcb_copper_prototype(
    weights: np.ndarray,
    input_vector: np.ndarray | None,
    output_dir: str | Path,
    **design_options: Any,
) -> dict[str, Any]:
    """Write geometry reports, isolated resistor routes, preview SVG and SPICE deck."""
    destination = Path(output_dir).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    design = encode_fixed_weight_matrix(weights, **design_options)
    vector = (
        np.zeros(design["matrix_shape"][1], dtype=np.float64)
        if input_vector is None
        else np.asarray(input_vector, dtype=np.float64)
    )
    deck, electrical = generate_matrix_spice_deck(design, vector)
    frontend_deck, frontend_report = generate_nonideal_frontend_spice_deck(design, vector)
    from .pcb_route import write_resistor_route_artifacts
    from .pcb_bus import build_bus_routes
    from .pcb_network import (
        build_bus_resistance_network,
        generate_bus_aware_spice_deck,
        generate_bus_aware_finite_gain_frontend_spice_deck,
    )
    from .pcb_kicad import write_kicad_pcb

    routes = write_resistor_route_artifacts(design, destination)
    buses = build_bus_routes(routes)
    bus_network = build_bus_resistance_network(
        buses,
        copper_thickness_um=float(design["copper_thickness_um"]),
        temperature_c=float(design["temperature_c"]),
    )
    (destination / "bus_resistance_network.json").write_text(
        json.dumps(bus_network, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "bus_routes.json").write_text(
        json.dumps(buses, indent=2) + "\n", encoding="utf-8"
    )
    bus_aware_deck, bus_aware_report = generate_bus_aware_spice_deck(
        design, bus_network, routes, vector.tolist()
    )
    (destination / "matrix_with_bus_parasitics.spice").write_text(
        bus_aware_deck, encoding="utf-8"
    )
    (destination / "bus_aware_simulation_report.json").write_text(
        json.dumps(bus_aware_report, indent=2) + "\n", encoding="utf-8"
    )

    combined_deck, combined_frontend_report = generate_bus_aware_finite_gain_frontend_spice_deck(
        design, bus_network, routes, vector.tolist(),
        input_voltage_scale_v=1e-3,
        transimpedance_ohm=10.0,
    )
    (destination / "matrix_with_bus_and_frontend.spice").write_text(
        combined_deck, encoding="utf-8"
    )
    (destination / "bus_frontend_report.json").write_text(
        json.dumps(combined_frontend_report, indent=2) + "\n", encoding="utf-8"
    )
    topology = build_copper_electrical_topology(design)
    (destination / "electrical_topology.json").write_text(
        json.dumps(topology, indent=2) + "\n", encoding="utf-8"
    )
    kicad_board = write_kicad_pcb(
        routes, buses, destination / "crossbar.kicad_pcb",
        copper_thickness_um=float(design["copper_thickness_um"]),
    )
    electrical_board = write_kicad_pcb(
        routes, buses, destination / "electrical" / "crossbar_electrical.kicad_pcb",
        copper_thickness_um=float(design["copper_thickness_um"]),
        electrical_net_ties=True,
    )
    design["electrical_kicad_board_reference"] = {
        "schema": electrical_board["schema"],
        "board_file": "electrical/crossbar_electrical.kicad_pcb",
        "footprint_count": electrical_board["footprint_count"],
        "resistor_net_tie_count": electrical_board["resistor_net_tie_count"],
        "track_segment_count": electrical_board["track_segment_count"],
        "net_count": electrical_board["net_count"],
        "net_names": electrical_board["net_names"],
        "connectivity_model": electrical_board["connectivity_model"],
    }
    design["kicad_board_reference"] = {
        "schema": kicad_board["schema"],
        "board_file": kicad_board["board_file"],
        "footprint_count": kicad_board["footprint_count"],
        "track_segment_count": kicad_board["track_segment_count"],
        "net_count": kicad_board["net_count"],
        "connectivity_model": kicad_board["connectivity_model"],
    }
    design["physical_route_reference"] = {
        "schema": routes["schema"],
        "trace_count": routes["trace_count"],
        "connectivity_status": routes["connectivity_status"],
        "manufacturing_status": routes["manufacturing_status"],
        "max_abs_centerline_length_error_mm": routes["validation"]["max_abs_centerline_length_error_mm"],
    }
    design["bus_finite_gain_frontend_reference"] = {
        "schema": combined_frontend_report["schema"],
        "deck_file": "matrix_with_bus_and_frontend.spice",
        "report_file": "bus_frontend_report.json",
        "output_nodes": combined_frontend_report["output_nodes"],
        "simulation_performed": False,
    }
    design["bus_aware_spice_reference"] = {
        "schema": bus_aware_report["schema"],
        "deck_file": "matrix_with_bus_parasitics.spice",
        "report_file": "bus_aware_simulation_report.json",
        "matrix_resistor_count": bus_aware_report["matrix_resistor_count"],
        "bus_trace_resistor_count": bus_aware_report["bus_trace_resistor_count"],
        "via_barrel_resistor_count": bus_aware_report["via_barrel_resistor_count"],
        "total_resistor_count": bus_aware_report["total_resistor_count"],
        "simulation_performed": False,
    }
    design["bus_resistance_network_reference"] = {
        "schema": bus_network["schema"],
        "node_count": bus_network["node_count"],
        "element_count": bus_network["element_count"],
        "bus_trace_element_count": bus_network["bus_trace_element_count"],
        "via_element_count": bus_network["via_element_count"],
        "stackup_assumption": bus_network["stackup_assumption"],
        "validation": bus_network["validation"],
    }
    design["physical_bus_reference"] = {
        "schema": buses["schema"],
        "net_count": buses["net_count"],
        "endpoint_via_count": buses["endpoint_via_count"],
        "segment_count": buses["segment_count"],
        "connectivity_status": buses["connectivity_status"],
        "manufacturing_status": buses["manufacturing_status"],
        "validation": buses["validation"],
    }
    design["electrical_topology_reference"] = {
        "schema": topology["schema"],
        "logical_node_count": topology["logical_node_count"],
        "resistor_element_count": topology["resistor_element_count"],
        "kicad_netlist_equivalent": topology["kicad_board_relationship"]["equivalent_to_this_resistor_separated_netlist"],
    }
    design["frontend_reference"] = {
        "schema": frontend_report["schema"], "model": frontend_report["model"],
        "parameters": frontend_report["parameters"], "included_effects": frontend_report["included_effects"],
        "omitted_effects": frontend_report["omitted_effects"],
        "ideal_quantized_geometry_reference_output_v": frontend_report["ideal_quantized_geometry_reference_output_v"],
    }
    design["electrical_reference"] = electrical
    (destination / "geometry_report.json").write_text(
        json.dumps(design, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "matrix.spice").write_text(deck, encoding="utf-8")
    (destination / "frontend.spice").write_text(frontend_deck, encoding="utf-8")
    (destination / "frontend_report.json").write_text(json.dumps(frontend_report, indent=2) + "\n", encoding="utf-8")
    (destination / "geometry_preview.svg").write_text(
        geometry_preview_svg(design), encoding="utf-8"
    )
    return design
