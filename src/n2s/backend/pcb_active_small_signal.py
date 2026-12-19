"""Small-signal nodal state extraction for R/C networks with VCCS devices.

This intentionally narrow parser supports independent resistors/capacitors and
linear voltage-controlled current sources (SPICE G devices). It is suitable for
controlled small-signal reference circuits, not vendor macromodels or full SPICE.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


_SUFFIXES = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}
_VALUE_RE = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([a-z]+)?",
    re.IGNORECASE,
)


def _parse_spice_value(token: str, reference: str, *, positive: bool) -> float:
    match = _VALUE_RE.fullmatch(token)
    if match is None:
        raise ValueError(f"Element {reference} has an unsupported numeric value {token!r}.")
    value = float(match.group(1))
    suffix = (match.group(2) or "").casefold()
    multiplier = 1.0
    if suffix:
        key = "meg" if suffix.startswith("meg") else suffix[0]
        if key not in _SUFFIXES:
            raise ValueError(f"Element {reference} has an unsupported value suffix {suffix!r}.")
        multiplier = _SUFFIXES[key]
    result = value * multiplier
    if not math.isfinite(result) or (positive and result <= 0.0):
        qualifier = "positive and finite" if positive else "finite"
        raise ValueError(f"Element {reference} value must be {qualifier}.")
    return result


def derive_active_rc_state_model_from_spice(
    deck_text: str,
    *,
    node_names: tuple[str, ...] | None = None,
    stability_tolerance_per_s: float = 1e-9,
) -> dict[str, Any]:
    """Build a nodal state model from R, C and linear VCCS (G) records.

    KCL is written as G_n x + C_n x_dot = 0. Resistors contribute the usual
    symmetric nodal conductance stamp. A SPICE VCCS contributes its signed
    transconductance to the output-node rows and control-node columns, so the
    resulting conductance matrix may be nonsymmetric or indefinite.

    Every state node must have a DC resistive path to ground and C_n must be
    positive definite. These constraints make A = -solve(C_n, G_n) well
    defined. This is a strict controlled-reference extractor, not a parser for
    arbitrary SPICE, subcircuits, VCVS devices, or vendor amplifier models.
    """
    if not isinstance(deck_text, str) or not deck_text.strip():
        raise ValueError("deck_text must be a non-empty SPICE text deck.")
    tolerance = float(stability_tolerance_per_s)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("stability_tolerance_per_s must be finite and non-negative.")

    devices: list[tuple[str, tuple[str, ...], float]] = []
    nodes: set[str] = set()
    references: set[str] = set()
    for line_number, raw in enumerate(deck_text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith((";", "$")):
            raise ValueError(f"Unsupported SPICE comment marker at line {line_number}.")
        if line.startswith(("+", ".")):
            raise ValueError(f"Unsupported SPICE continuation/directive at line {line_number}.")
        tokens = line.split()
        reference = tokens[0]
        kind = reference[0].casefold()
        expected = {"r": 4, "c": 4, "g": 6}.get(kind)
        if expected is None or len(tokens) != expected:
            raise ValueError(
                f"Unsupported SPICE element at line {line_number}; "
                "only four-token R/C and six-token G devices are supported."
            )
        key = reference.casefold()
        if key in references:
            raise ValueError(f"Duplicate element reference {reference!r}.")
        references.add(key)
        terminals = tuple(token.casefold() for token in tokens[1:-1])
        if kind in {"r", "c"} and terminals[0] == terminals[1]:
            raise ValueError(f"Element {reference} has identical terminals.")
        if kind == "g" and terminals[0] == terminals[1]:
            raise ValueError(f"VCCS {reference} has identical output terminals.")
        value = _parse_spice_value(
            tokens[-1], reference, positive=kind in {"r", "c"}
        )
        devices.append((kind, terminals, value))
        nodes.update(node for node in terminals if node != "0")

    if not nodes:
        raise ValueError("SPICE deck has no non-ground nodes.")
    if node_names is None:
        ordered = tuple(sorted(nodes))
    else:
        if (
            not isinstance(node_names, tuple)
            or len(node_names) != len(nodes)
            or any(not isinstance(name, str) or not name.strip() for name in node_names)
            or len({name.casefold() for name in node_names}) != len(node_names)
            or {name.casefold() for name in node_names} != nodes
        ):
            raise ValueError("node_names must enumerate every non-ground node exactly once.")
        ordered = node_names

    index = {name.casefold(): position for position, name in enumerate(ordered)}
    conductance = np.zeros((len(ordered), len(ordered)), dtype=np.float64)
    capacitance = np.zeros_like(conductance)

    resistor_adjacency = {name: set() for name in nodes}
    resistor_grounded: set[str] = set()

    def stamp_branch(matrix: np.ndarray, node_a: str, node_b: str, value: float) -> None:
        if node_a != "0":
            ia = index[node_a]
            matrix[ia, ia] += value
        if node_b != "0":
            ib = index[node_b]
            matrix[ib, ib] += value
        if node_a != "0" and node_b != "0":
            ia, ib = index[node_a], index[node_b]
            matrix[ia, ib] -= value
            matrix[ib, ia] -= value

    for kind, terminals, value in devices:
        if kind == "r":
            node_a, node_b = terminals
            stamp_branch(conductance, node_a, node_b, 1.0 / value)
            if node_a == "0":
                resistor_grounded.add(node_b)
            elif node_b == "0":
                resistor_grounded.add(node_a)
            else:
                resistor_adjacency[node_a].add(node_b)
                resistor_adjacency[node_b].add(node_a)
        elif kind == "c":
            stamp_branch(capacitance, terminals[0], terminals[1], value)
        else:
            out_p, out_n, control_p, control_n = terminals
            # Current flows from out_p to out_n with value * (Vcp - Vcn).
            for row_node, sign in ((out_p, 1.0), (out_n, -1.0)):
                if row_node == "0":
                    continue
                row = index[row_node]
                if control_p != "0":
                    conductance[row, index[control_p]] += sign * value
                if control_n != "0":
                    conductance[row, index[control_n]] -= sign * value

    reachable = set(resistor_grounded)
    pending = list(reachable)
    while pending:
        current = pending.pop()
        for neighbor in resistor_adjacency[current]:
            if neighbor not in reachable:
                reachable.add(neighbor)
                pending.append(neighbor)
    if reachable != nodes:
        raise ValueError(
            "Every state node must have a DC resistive path to ground; floating nodes: "
            + ", ".join(sorted(nodes - reachable))
            + "."
        )

    if not np.allclose(capacitance, capacitance.T, rtol=1e-10, atol=1e-18):
        raise ValueError("Capacitance matrix must be symmetric.")
    try:
        np.linalg.cholesky(capacitance)
    except np.linalg.LinAlgError:
        raise ValueError("Capacitance matrix must be positive definite.") from None

    state_matrix = -np.linalg.solve(capacitance, conductance)
    poles = sorted(
        (complex(value) for value in np.linalg.eigvals(state_matrix.astype(np.complex128))),
        key=lambda value: (float(value.real), float(value.imag)),
    )
    maximum_real = float(max(value.real for value in poles))
    if maximum_real < -tolerance:
        classification = "asymptotically_stable"
    elif maximum_real > tolerance:
        classification = "unstable"
    else:
        classification = "marginal_or_unresolved"

    return {
        "schema": "n2s.active-rc-vccs-state-model/v1",
        "node_names": list(ordered),
        "element_count": len(devices),
        "resistor_count": sum(kind == "r" for kind, _, _ in devices),
        "capacitor_count": sum(kind == "c" for kind, _, _ in devices),
        "vccs_count": sum(kind == "g" for kind, _, _ in devices),
        "conductance_matrix_siemens": conductance.tolist(),
        "capacitance_matrix_farad": capacitance.tolist(),
        "state_matrix_per_s": state_matrix.tolist(),
        "poles_per_s": [
            {"real": float(value.real), "imag": float(value.imag)} for value in poles
        ],
        "maximum_pole_real_part_per_s": maximum_real,
        "stability_tolerance_per_s": tolerance,
        "classification": classification,
        "derivation": "state_matrix = -solve(C_n, G_n) for G_n*x + C_n*xdot = 0",
        "topology_inferred_from_spice": True,
        "active_small_signal_devices_supported": ["linear VCCS (G)"],
        "vendor_tia_model_supported": False,
        "all_loops_nulled_base_stability": "not_verified",
        "measurement_scope": (
            "strict R/C/VCCS controlled small-signal reference only; not arbitrary "
            "SPICE, VCVS/subcircuits, a vendor amplifier, or an all-loops-nulled "
            "TIA stability proof"
        ),
    }
