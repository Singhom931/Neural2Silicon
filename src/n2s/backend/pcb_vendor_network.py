"""Vendor op-amp TIA testbench connected to the distributed PCB copper network.

The generated deck is a reusable integration harness. It does not select,
validate, or endorse a vendor device; the supplied model's pin order and
operating limits must be checked against its datasheet.
"""
from __future__ import annotations


def validate_vendor_tia_feedback_cut_plan(
    candidate_break_port: dict[str, Any],
    interrupted_element_references: list[str],
    dc_restoration: dict[str, Any],
    *,
    deck_text: str | None = None,
) -> dict[str, Any]:
    """Validate a proposed feedback cut against an audited physical branch.

    Every parallel feedback element must be interrupted. The restoration path
    must be a separately named, positive, finite resistor from the positive
    port terminal to the negative terminal, preserving the DC connection
    without silently bypassing the proposed AC injection port.

    When deck_text is supplied, the interrupted references must be absent and
    the restoration resistor must exist in that SPICE deck with the declared
    endpoints and resistance. Without deck_text this remains a contract check.
    Neither mode generates injection sources, proves operating-point equality,
    or establishes loop-gain/stability validity.
    """
    if not isinstance(candidate_break_port, dict):
        raise TypeError("candidate_break_port must be a mapping.")
    if not isinstance(dc_restoration, dict):
        raise TypeError("dc_restoration must be a mapping.")
    contract = candidate_break_port.get("cut_contract")
    branches = candidate_break_port.get("branches")
    if not isinstance(contract, dict) or contract.get("schema") != (
        "n2s.parallel-feedback-cut-contract/v1"
    ):
        raise ValueError("candidate_break_port must contain a supported cut contract.")
    if not isinstance(branches, list) or not branches:
        raise ValueError("candidate_break_port must contain at least one physical branch.")
    if (
        contract.get("all_parallel_elements_must_be_interrupted") is not True
        or contract.get("dc_operating_point_must_be_restored") is not True
    ):
        raise ValueError("Cut contract must require complete interruption and DC restoration.")

    positive = candidate_break_port.get("terminal_positive")
    negative = candidate_break_port.get("terminal_negative")
    contract_positive = contract.get("positive_terminal")
    contract_negative = contract.get("negative_terminal")
    if (
        not isinstance(positive, str) or not positive
        or not isinstance(negative, str) or not negative
        or positive.casefold() == negative.casefold()
        or not isinstance(contract_positive, str)
        or not isinstance(contract_negative, str)
        or contract_positive.casefold() != positive.casefold()
        or contract_negative.casefold() != negative.casefold()
    ):
        raise ValueError("Cut contract terminals do not match the audited feedback port.")

    expected: dict[str, str] = {}
    for branch in branches:
        if not isinstance(branch, dict):
            raise ValueError("Every feedback branch must be a mapping.")
        reference, kind = branch.get("reference"), branch.get("kind")
        node_a, node_b = branch.get("node_a"), branch.get("node_b")
        if (
            not isinstance(reference, str) or not reference
            or not isinstance(kind, str) or not kind
            or not isinstance(node_a, str) or not isinstance(node_b, str)
            or {node_a.casefold(), node_b.casefold()}
            != {positive.casefold(), negative.casefold()}
        ):
            raise ValueError("Feedback branch endpoints must span the complete audited port.")
        folded = reference.casefold()
        if folded in expected:
            raise ValueError("Audited feedback branch references must be unique.")
        expected[folded] = reference

    contract_refs = contract.get("element_references")
    contract_kinds = contract.get("element_kinds")
    if (
        not isinstance(contract_refs, list)
        or [str(item).casefold() for item in contract_refs] != list(expected)
        or not isinstance(contract_kinds, list)
        or [branch["kind"].casefold() for branch in branches] != [
            str(item).casefold() for item in contract_kinds
        ]
    ):
        raise ValueError("Cut contract element inventory differs from audited branches.")

    if not isinstance(interrupted_element_references, list) or any(
        not isinstance(item, str) or not item for item in interrupted_element_references
    ):
        raise TypeError("interrupted_element_references must be a list of non-empty references.")
    actual = [item.casefold() for item in interrupted_element_references]
    if len(actual) != len(set(actual)):
        raise ValueError("Interrupted feedback element references must be unique.")
    missing = [reference for folded, reference in expected.items() if folded not in actual]
    unexpected = [
        item for item in interrupted_element_references if item.casefold() not in expected
    ]
    complete = not missing and not unexpected
    if not complete:
        raise ValueError(
            "Proposed cut must interrupt every parallel feedback element "
            f"(missing={missing}, unexpected={unexpected})."
        )

    restoration_reference = dc_restoration.get("reference")
    restoration_kind = dc_restoration.get("kind")
    restoration_positive = dc_restoration.get("node_a")
    restoration_negative = dc_restoration.get("node_b")
    restoration_resistance = dc_restoration.get("resistance_ohm")
    if (
        not isinstance(restoration_reference, str)
        or not re.fullmatch(r"R[A-Za-z0-9_]*", restoration_reference, re.IGNORECASE)
        or restoration_reference.casefold() in set(expected) | set(actual)
        or restoration_kind != "resistor"
        or not isinstance(restoration_positive, str)
        or not isinstance(restoration_negative, str)
        or restoration_positive.casefold() != positive.casefold()
        or restoration_negative.casefold() != negative.casefold()
        or isinstance(restoration_resistance, bool)
        or not isinstance(restoration_resistance, (int, float))
        or not math.isfinite(float(restoration_resistance))
        or restoration_resistance <= 0
    ):
        raise ValueError(
            "DC restoration must be a separate positive finite resistor from the "
            "positive terminal to the negative terminal."
        )

    deck_evidence: dict[str, Any] | None = None
    if deck_text is not None:
        if not isinstance(deck_text, str) or not deck_text.strip():
            raise ValueError("deck_text must be a non-empty SPICE deck string.")
        deck_devices: dict[str, list[str]] = {}
        in_control = False
        for line_number, raw_line in enumerate(deck_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("*"):
                continue
            directive = line.casefold()
            if directive == ".control":
                if in_control:
                    raise ValueError(f"Nested SPICE .control block at line {line_number}.")
                in_control = True
                continue
            if directive == ".endc":
                if not in_control:
                    raise ValueError(f"SPICE .endc without .control at line {line_number}.")
                in_control = False
                break
            if directive == ".end":
                if in_control:
                    raise ValueError(f"SPICE .end encountered inside .control at line {line_number}.")
                break
            if in_control:
                continue
            if line.startswith("+"):
                raise ValueError("SPICE continuation syntax is unsupported for cut-plan deck validation.")
            tokens = line.split()
            if not tokens:
                continue
            reference = tokens[0].casefold()
            if reference.startswith("."):
                # Directives are not device references. Topology-bearing or
                # structural directives are rejected because this validator
                # does not expand subcircuits, parameters, conditionals, etc.
                directive_name = reference
                if directive_name == ".include":
                    raise ValueError(
                        "SPICE .include directives are unsupported in cut-plan deck validation; "
                        "the referenced topology is not expanded."
                    )
                if directive_name not in {".option", ".temp", ".title", ".end", ".save", ".probe"}:
                    raise ValueError(
                        f"Unsupported SPICE directive {tokens[0]!r} in cut-plan deck validation."
                    )
                continue
            # The validator only understands ordinary two-terminal R/C
            # devices for this cut-plan evidence. Unknown device families,
            # malformed records, and parameterized values cannot establish
            # that the physical feedback topology is represented faithfully.
            kind = reference[:1]
            expected_tokens = 4 if kind in {"r", "c"} else None
            if expected_tokens is None or len(tokens) != expected_tokens:
                raise ValueError(
                    f"Unsupported or malformed SPICE device record at line {line_number}."
                )
            try:
                numeric_value = float(tokens[3])
            except ValueError:
                raise ValueError(
                    f"Unsupported or malformed SPICE device value at line {line_number}."
                ) from None
            if not math.isfinite(numeric_value) or numeric_value <= 0.0:
                raise ValueError(
                    f"Unsupported or malformed SPICE device value at line {line_number}."
                )
            if reference in deck_devices:
                raise ValueError(f"Duplicate SPICE device reference {tokens[0]!r} in cut-plan deck.")
            deck_devices[reference] = tokens
        if in_control:
            raise ValueError("Unterminated SPICE .control block.")
        still_present = [reference for reference in interrupted_element_references
                         if reference.casefold() in deck_devices]
        if still_present:
            raise ValueError(
                "Interrupted feedback elements are still present in cut-plan deck "
                f"(references={still_present})."
            )
        restoration_tokens = deck_devices.get(restoration_reference.casefold())
        if (
            restoration_tokens is None
            or len(restoration_tokens) != 4
            or restoration_tokens[0][0:1].casefold() != "r"
            or restoration_tokens[1].casefold() != restoration_positive.casefold()
            or restoration_tokens[2].casefold() != restoration_negative.casefold()
        ):
            raise ValueError(
                "DC restoration resistor is missing or its deck endpoints do not match the plan."
            )
        try:
            deck_resistance = float(restoration_tokens[3])
        except ValueError:
            raise ValueError("DC restoration deck resistance must be a numeric literal.") from None
        if not math.isfinite(deck_resistance) or not math.isclose(
            deck_resistance, float(restoration_resistance), rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError("DC restoration deck resistance differs from the declared plan.")
        deck_evidence = {
            "validated": True,
            "interrupted_elements_absent": True,
            "restoration_element_present": True,
            "restoration_resistance_ohm": deck_resistance,
        }

    return {
        "schema": "n2s.vendor-tia-feedback-cut-plan-validation/v1",
        "valid": True,
        "status": "topology_contract_satisfied",
        "port_id": candidate_break_port.get("port_id"),
        "interrupted_element_references": [
            expected[item] for item in actual
        ],
        "interrupted_element_count": len(actual),
        "dc_restoration": {
            "reference": restoration_reference,
            "kind": restoration_kind,
            "node_a": restoration_positive,
            "node_b": restoration_negative,
            "resistance_ohm": float(restoration_resistance),
        },
        "deck_topology_checked": deck_evidence is not None,
        "deck_topology_evidence": deck_evidence,
        "dc_operating_point_verified": False,
        "operating_point_equivalence_status": "not_measured",
        "injection_topology_generated": False,
        "return_ratio_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "The proposed cut interrupts the complete audited parallel feedback "
            "branch and declares a separate DC restoration resistor. This does not "
            "verify bias equality, injection polarity, remaining-loop terminations, "
            "return-ratio extraction, or stability."
        ),
    }



def validate_vendor_tia_multiport_feedback_cut_plan(
    manifest: dict[str, Any],
    cut_plans: list[dict[str, Any]],
    *,
    deck_text: str | None = None,
) -> dict[str, Any]:
    """Validate complete sequential cuts for every audited feedback port.

    Every manifest loop must have one ordered cut plan with unique interrupted
    elements and a distinct DC restoration reference. With deck_text, all cuts
    are checked against the same resulting SPICE deck. This is topology-only:
    it does not create injections, measure return ratios, or prove stability.
    """
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a mapping.")
    if manifest.get("schema") != "n2s.vendor-tia-feedback-experiment-manifest/v1":
        raise ValueError("Unsupported vendor-TIA feedback manifest schema.")
    loop_order = manifest.get("loop_order")
    if (
        not isinstance(loop_order, list) or not loop_order
        or any(not isinstance(item, str) or not item for item in loop_order)
        or len(set(loop_order)) != len(loop_order)
    ):
        raise ValueError("Manifest loop_order must contain unique non-empty loop identifiers.")
    if not isinstance(cut_plans, list) or len(cut_plans) != len(loop_order):
        raise ValueError("A cut plan is required for every manifest feedback loop.")

    validated: list[dict[str, Any]] = []
    seen_elements: set[str] = set()
    seen_restorations: set[str] = set()
    for index, plan in enumerate(cut_plans):
        if not isinstance(plan, dict):
            raise TypeError(f"Cut plan {index} must be a mapping.")
        loop_id = loop_order[index]
        port = plan.get("candidate_break_port")
        if not isinstance(port, dict):
            raise ValueError(f"Cut plan {loop_id!r} has no candidate feedback port.")
        if plan.get("loop_id") != loop_id:
            raise ValueError(f"Cut plan order mismatch at index {index}: expected {loop_id!r}.")
        if port.get("port_id") != f"FB_{loop_id}":
            raise ValueError(f"Cut plan port does not identify loop {loop_id!r}.")
        # Bind the proposed cut to the topology audit's immutable manifest
        # inventory. Checking a port only against itself would allow a caller
        # to replace its branches while retaining the same FB_* identifier.
        manifest_ports = manifest.get("ports")
        if not isinstance(manifest_ports, list) or len(manifest_ports) != len(loop_order):
            raise ValueError("Manifest physical feedback-port inventory is incomplete.")
        manifest_port = manifest_ports[index]
        branches = port.get("branches")
        physical_elements = (
            manifest_port.get("physical_branch_elements")
            if isinstance(manifest_port, dict) else None
        )
        if (
            not isinstance(manifest_port, dict)
            or manifest_port.get("loop_id") != loop_id
            or not isinstance(branches, list)
            or not isinstance(physical_elements, list)
            or manifest_port.get("port_index") != index
            or not isinstance(manifest_port.get("positive_terminal"), str)
            or not isinstance(manifest_port.get("negative_terminal"), str)
            or not isinstance(port.get("terminal_positive"), str)
            or not isinstance(port.get("terminal_negative"), str)
            or port["terminal_positive"].casefold()
            != manifest_port["positive_terminal"].casefold()
            or port["terminal_negative"].casefold()
            != manifest_port["negative_terminal"].casefold()
            or len(branches) != len(physical_elements)
        ):
            raise ValueError(
                f"Candidate break port differs from manifest physical branch inventory for loop {loop_id!r}."
            )
        for branch, physical in zip(branches, physical_elements):
            if (
                not isinstance(branch, dict)
                or not isinstance(physical, dict)
                or any(
                    not isinstance(branch.get(field), str)
                    or not isinstance(physical.get(field), str)
                    or branch[field].casefold() != physical[field].casefold()
                    for field in ("reference", "kind", "node_a", "node_b")
                )
            ):
                raise ValueError(
                    f"Candidate break port differs from manifest physical branch inventory for loop {loop_id!r}."
                )
        interrupted = plan.get("interrupted_element_references")
        restoration = plan.get("dc_restoration")
        if not isinstance(interrupted, list):
            raise TypeError(f"Cut plan {loop_id!r} interrupted references must be a list.")
        if any(not isinstance(item, str) or not item for item in interrupted):
            raise TypeError(f"Cut plan {loop_id!r} contains invalid element references.")
        folded = [item.casefold() for item in interrupted]
        if len(set(folded)) != len(folded):
            raise ValueError(f"Cut plan {loop_id!r} contains duplicate element references.")
        overlap = seen_elements.intersection(folded)
        if overlap:
            raise ValueError(f"Feedback elements are reused across cut plans: {sorted(overlap)}.")
        seen_elements.update(folded)
        if not isinstance(restoration, dict) or not isinstance(restoration.get("reference"), str):
            raise ValueError(f"Cut plan {loop_id!r} has no named DC restoration resistor.")
        restore_ref = restoration["reference"].casefold()
        if restore_ref in seen_restorations or restore_ref in seen_elements:
            raise ValueError(f"DC restoration reference {restoration['reference']!r} is reused across ports.")
        seen_restorations.add(restore_ref)
        validated.append(validate_vendor_tia_feedback_cut_plan(
            port, interrupted, restoration, deck_text=deck_text
        ))

    if seen_elements.intersection(seen_restorations):
        raise ValueError("A DC restoration reference collides with a feedback element reference.")
    return {
        "schema": "n2s.vendor-tia-multiport-feedback-cut-plan-validation/v1",
        "valid": True,
        "structural_validation_passed": True,
        "status": "structural_feedback_cut_plan_validated",
        "electrical_qualification_status": "not_performed",
        "qualification_scope": "structural_topology_only",
        "dimension": len(loop_order),
        "loop_order": list(loop_order),
        "validated_loop_ids": list(loop_order),
        "total_interrupted_element_count": sum(item["interrupted_element_count"] for item in validated),
        "deck_topology_checked": deck_text is not None,
        "per_port": validated,
        "dc_operating_point_verified": False,
        "injection_topology_generated": False,
        "injection_source_polarity_verified": False,
        "probe_mapping_verified": False,
        "non_injected_loop_terminations_verified": False,
        "sequential_neutralization_verified": False,
        "return_ratio_matrix_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
        "remaining_validation_gates": [
            "matched_dc_operating_point_for_every_excitation",
            "verified_source_current_sign_and_probe_orientation",
            "all_non_injected_feedback_ports_properly_terminated",
            "sequential_neutralization_topology_verified",
            "all_loops_nulled_base_stability_verified",
            "coupled_stable_and_unstable_reference_matrix_recovered",
        ],
        "interpretation": (
            "This result validates only the proposed physical branch cuts and "
            "declared DC-restoration resistor topology. It does not generate "
            "injection sources, verify source/probe orientation, measure return "
            "ratios, prove sequential neutralization or establish the stability "
            "of the all-loops-nulled circuit."
        ),
    }

def generate_vendor_tia_multiport_voltage_injection_cut_decks(
    deck_text: str,
    deck_report: dict[str, Any],
    *,
    dc_restoration_resistance_ohm: float = 1e9,
    ac_injection_voltage_v: float = 1.0,
) -> dict[str, Any]:
    """Generate one independent voltage-cut deck for each audited feedback loop.

    This ordered batch does not compose the cuts into one sequentially nulled
    circuit. Other-loop termination, paired current injection, operating-point
    equivalence, return-ratio extraction and stability remain unverified.
    """
    audit = audit_vendor_tia_feedback_topology(deck_text, deck_report)
    manifest = audit.get("multiport_experiment_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("Fresh topology audit did not produce a multiport manifest.")
    manifest_validation = validate_vendor_tia_feedback_manifest_against_audit(
        deck_text, deck_report, manifest
    )
    loop_order = manifest.get("loop_order")
    if (
        not isinstance(loop_order, list)
        or not loop_order
        or any(not isinstance(item, str) or not item for item in loop_order)
        or len(loop_order) != len(set(loop_order))
        or len(loop_order) != len(audit.get("loops", []))
    ):
        raise ValueError("Audited multiport manifest has an invalid loop order.")

    candidates = []
    for index, loop_id in enumerate(loop_order):
        candidate_deck, candidate_report = generate_vendor_tia_voltage_injection_cut_deck(
            deck_text,
            deck_report,
            loop_id,
            dc_restoration_resistance_ohm=dc_restoration_resistance_ohm,
            ac_injection_voltage_v=ac_injection_voltage_v,
        )
        if (
            candidate_report.get("loop_id") != loop_id
            or candidate_report.get("remaining_feedback_ports_unchanged") is not True
        ):
            raise ValueError(f"Candidate for loop {loop_id!r} violates the audited loop contract.")
        candidates.append({
            "sequence_index": index,
            "loop_id": loop_id,
            "deck_text": candidate_deck,
            "report": candidate_report,
            "previously_neutralized_loops": [],
            "remaining_loops_termination_status": "not_verified",
            "sequential_neutralization_verified": False,
        })

    return {
        "schema": "n2s.vendor-tia-multiport-voltage-injection-candidates/v1",
        "dimension": len(candidates),
        "loop_order": list(loop_order),
        "manifest_validation": manifest_validation,
        "candidates": candidates,
        "candidate_decks_generated": True,
        "simulations_performed": False,
        "paired_current_injection_decks_generated": False,
        "sequential_neutralization_verified": False,
        "return_ratio_matrix_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
        "interpretation": (
            "One independent cut candidate was generated for each audited feedback "
            "port. These are not combined sequential experiments; remaining-loop "
            "termination, paired current injection, bias matching, return-ratio "
            "extraction and stability have not been validated."
        ),
    }


"""Vendor op-amp TIA testbench connected to the distributed PCB copper network.

The generated deck is a reusable integration harness. It does not select,
validate, or endorse a vendor device; the supplied model's pin order and
operating limits must be checked against its datasheet.
"""
from __future__ import annotations


def validate_vendor_tia_feedback_cut_plan(
    candidate_break_port: dict[str, Any],
    interrupted_element_references: list[str],
    dc_restoration: dict[str, Any],
    *,
    deck_text: str | None = None,
) -> dict[str, Any]:
    """Validate a proposed feedback cut against an audited physical branch.

    Every parallel feedback element must be interrupted. The restoration path
    must be a separately named, positive, finite resistor from the positive
    port terminal to the negative terminal, preserving the DC connection
    without silently bypassing the proposed AC injection port.

    When deck_text is supplied, the interrupted references must be absent and
    the restoration resistor must exist in that SPICE deck with the declared
    endpoints and resistance. Without deck_text this remains a contract check.
    Neither mode generates injection sources, proves operating-point equality,
    or establishes loop-gain/stability validity.
    """
    if not isinstance(candidate_break_port, dict):
        raise TypeError("candidate_break_port must be a mapping.")
    if not isinstance(dc_restoration, dict):
        raise TypeError("dc_restoration must be a mapping.")
    contract = candidate_break_port.get("cut_contract")
    branches = candidate_break_port.get("branches")
    if not isinstance(contract, dict) or contract.get("schema") != (
        "n2s.parallel-feedback-cut-contract/v1"
    ):
        raise ValueError("candidate_break_port must contain a supported cut contract.")
    if not isinstance(branches, list) or not branches:
        raise ValueError("candidate_break_port must contain at least one physical branch.")
    if (
        contract.get("all_parallel_elements_must_be_interrupted") is not True
        or contract.get("dc_operating_point_must_be_restored") is not True
    ):
        raise ValueError("Cut contract must require complete interruption and DC restoration.")

    positive = candidate_break_port.get("terminal_positive")
    negative = candidate_break_port.get("terminal_negative")
    contract_positive = contract.get("positive_terminal")
    contract_negative = contract.get("negative_terminal")
    if (
        not isinstance(positive, str) or not positive
        or not isinstance(negative, str) or not negative
        or positive.casefold() == negative.casefold()
        or not isinstance(contract_positive, str)
        or not isinstance(contract_negative, str)
        or contract_positive.casefold() != positive.casefold()
        or contract_negative.casefold() != negative.casefold()
    ):
        raise ValueError("Cut contract terminals do not match the audited feedback port.")

    expected: dict[str, str] = {}
    for branch in branches:
        if not isinstance(branch, dict):
            raise ValueError("Every feedback branch must be a mapping.")
        reference, kind = branch.get("reference"), branch.get("kind")
        node_a, node_b = branch.get("node_a"), branch.get("node_b")
        if (
            not isinstance(reference, str) or not reference
            or not isinstance(kind, str) or not kind
            or not isinstance(node_a, str) or not isinstance(node_b, str)
            or {node_a.casefold(), node_b.casefold()}
            != {positive.casefold(), negative.casefold()}
        ):
            raise ValueError("Feedback branch endpoints must span the complete audited port.")
        folded = reference.casefold()
        if folded in expected:
            raise ValueError("Audited feedback branch references must be unique.")
        expected[folded] = reference

    contract_refs = contract.get("element_references")
    contract_kinds = contract.get("element_kinds")
    if (
        not isinstance(contract_refs, list)
        or [str(item).casefold() for item in contract_refs] != list(expected)
        or not isinstance(contract_kinds, list)
        or [branch["kind"].casefold() for branch in branches] != [
            str(item).casefold() for item in contract_kinds
        ]
    ):
        raise ValueError("Cut contract element inventory differs from audited branches.")

    if not isinstance(interrupted_element_references, list) or any(
        not isinstance(item, str) or not item for item in interrupted_element_references
    ):
        raise TypeError("interrupted_element_references must be a list of non-empty references.")
    actual = [item.casefold() for item in interrupted_element_references]
    if len(actual) != len(set(actual)):
        raise ValueError("Interrupted feedback element references must be unique.")
    missing = [reference for folded, reference in expected.items() if folded not in actual]
    unexpected = [
        item for item in interrupted_element_references if item.casefold() not in expected
    ]
    complete = not missing and not unexpected
    if not complete:
        raise ValueError(
            "Proposed cut must interrupt every parallel feedback element "
            f"(missing={missing}, unexpected={unexpected})."
        )

    restoration_reference = dc_restoration.get("reference")
    restoration_kind = dc_restoration.get("kind")
    restoration_positive = dc_restoration.get("node_a")
    restoration_negative = dc_restoration.get("node_b")
    restoration_resistance = dc_restoration.get("resistance_ohm")
    if (
        not isinstance(restoration_reference, str)
        or not re.fullmatch(r"R[A-Za-z0-9_]*", restoration_reference, re.IGNORECASE)
        or restoration_reference.casefold() in set(expected) | set(actual)
        or restoration_kind != "resistor"
        or not isinstance(restoration_positive, str)
        or not isinstance(restoration_negative, str)
        or restoration_positive.casefold() != positive.casefold()
        or restoration_negative.casefold() != negative.casefold()
        or isinstance(restoration_resistance, bool)
        or not isinstance(restoration_resistance, (int, float))
        or not math.isfinite(float(restoration_resistance))
        or restoration_resistance <= 0
    ):
        raise ValueError(
            "DC restoration must be a separate positive finite resistor from the "
            "positive terminal to the negative terminal."
        )

    deck_evidence: dict[str, Any] | None = None
    if deck_text is not None:
        if not isinstance(deck_text, str) or not deck_text.strip():
            raise ValueError("deck_text must be a non-empty SPICE deck string.")
        deck_devices: dict[str, list[str]] = {}
        in_control = False
        for line_number, raw_line in enumerate(deck_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("*"):
                continue
            directive = line.casefold()
            if directive == ".control":
                if in_control:
                    raise ValueError(f"Nested SPICE .control block at line {line_number}.")
                in_control = True
                continue
            if directive == ".endc":
                if not in_control:
                    raise ValueError(f"SPICE .endc without .control at line {line_number}.")
                in_control = False
                break
            if directive == ".end":
                if in_control:
                    raise ValueError(f"SPICE .end encountered inside .control at line {line_number}.")
                break
            if in_control:
                continue
            if line.startswith("+"):
                raise ValueError("SPICE continuation syntax is unsupported for cut-plan deck validation.")
            tokens = line.split()
            if not tokens:
                continue
            reference = tokens[0].casefold()
            if reference.startswith("."):
                # Directives are not device references. Topology-bearing or
                # structural directives are rejected because this validator
                # does not expand subcircuits, parameters, conditionals, etc.
                directive_name = reference
                if directive_name == ".include":
                    raise ValueError(
                        "SPICE .include directives are unsupported in cut-plan deck validation; "
                        "the referenced topology is not expanded."
                    )
                if directive_name not in {".option", ".temp", ".title", ".end", ".save", ".probe"}:
                    raise ValueError(
                        f"Unsupported SPICE directive {tokens[0]!r} in cut-plan deck validation."
                    )
                continue
            # The validator only understands ordinary two-terminal R/C
            # devices for this cut-plan evidence. Unknown device families,
            # malformed records, and parameterized values cannot establish
            # that the physical feedback topology is represented faithfully.
            kind = reference[:1]
            expected_tokens = 4 if kind in {"r", "c"} else None
            if expected_tokens is None or len(tokens) != expected_tokens:
                raise ValueError(
                    f"Unsupported or malformed SPICE device record at line {line_number}."
                )
            try:
                numeric_value = float(tokens[3])
            except ValueError:
                raise ValueError(
                    f"Unsupported or malformed SPICE device value at line {line_number}."
                ) from None
            if not math.isfinite(numeric_value) or numeric_value <= 0.0:
                raise ValueError(
                    f"Unsupported or malformed SPICE device value at line {line_number}."
                )
            if reference in deck_devices:
                raise ValueError(f"Duplicate SPICE device reference {tokens[0]!r} in cut-plan deck.")
            deck_devices[reference] = tokens
        if in_control:
            raise ValueError("Unterminated SPICE .control block.")
        still_present = [reference for reference in interrupted_element_references
                         if reference.casefold() in deck_devices]
        if still_present:
            raise ValueError(
                "Interrupted feedback elements are still present in cut-plan deck "
                f"(references={still_present})."
            )
        restoration_tokens = deck_devices.get(restoration_reference.casefold())
        if (
            restoration_tokens is None
            or len(restoration_tokens) != 4
            or restoration_tokens[0][0:1].casefold() != "r"
            or restoration_tokens[1].casefold() != restoration_positive.casefold()
            or restoration_tokens[2].casefold() != restoration_negative.casefold()
        ):
            raise ValueError(
                "DC restoration resistor is missing or its deck endpoints do not match the plan."
            )
        try:
            deck_resistance = float(restoration_tokens[3])
        except ValueError:
            raise ValueError("DC restoration deck resistance must be a numeric literal.") from None
        if not math.isfinite(deck_resistance) or not math.isclose(
            deck_resistance, float(restoration_resistance), rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError("DC restoration deck resistance differs from the declared plan.")
        deck_evidence = {
            "validated": True,
            "interrupted_elements_absent": True,
            "restoration_element_present": True,
            "restoration_resistance_ohm": deck_resistance,
        }

    return {
        "schema": "n2s.vendor-tia-feedback-cut-plan-validation/v1",
        "valid": True,
        "structural_validation_passed": True,
        "status": "structural_feedback_manifest_validated",
        "electrical_qualification_status": "not_performed",
        "qualification_scope": "structural_topology_inventory_only",
        "operating_point_equivalence_status": "not_measured",
        "status": "topology_contract_satisfied",
        "port_id": candidate_break_port.get("port_id"),
        "interrupted_element_references": [
            expected[item] for item in actual
        ],
        "interrupted_element_count": len(actual),
        "dc_restoration": {
            "reference": restoration_reference,
            "kind": restoration_kind,
            "node_a": restoration_positive,
            "node_b": restoration_negative,
            "resistance_ohm": float(restoration_resistance),
        },
        "deck_topology_checked": deck_evidence is not None,
        "deck_topology_evidence": deck_evidence,
        "dc_operating_point_verified": False,
        "operating_point_equivalence_status": "not_measured",
        "injection_topology_generated": False,
        "return_ratio_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "The proposed cut interrupts the complete audited parallel feedback "
            "branch and declares a separate DC restoration resistor. This does not "
            "verify bias equality, injection polarity, remaining-loop terminations, "
            "return-ratio extraction, or stability."
        ),
    }



def validate_vendor_tia_multiport_feedback_cut_plan(
    manifest: dict[str, Any],
    cut_plans: list[dict[str, Any]],
    *,
    deck_text: str | None = None,
) -> dict[str, Any]:
    """Validate complete sequential cuts for every audited feedback port.

    Every manifest loop must have one ordered cut plan with unique interrupted
    elements and a distinct DC restoration reference. With deck_text, all cuts
    are checked against the same resulting SPICE deck. This is topology-only:
    it does not create injections, measure return ratios, or prove stability.
    """
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a mapping.")
    if manifest.get("schema") != "n2s.vendor-tia-feedback-experiment-manifest/v1":
        raise ValueError("Unsupported vendor-TIA feedback manifest schema.")
    loop_order = manifest.get("loop_order")
    if (
        not isinstance(loop_order, list) or not loop_order
        or any(not isinstance(item, str) or not item for item in loop_order)
        or len(set(loop_order)) != len(loop_order)
    ):
        raise ValueError("Manifest loop_order must contain unique non-empty loop identifiers.")
    if not isinstance(cut_plans, list) or len(cut_plans) != len(loop_order):
        raise ValueError("A cut plan is required for every manifest feedback loop.")

    validated: list[dict[str, Any]] = []
    seen_elements: set[str] = set()
    seen_restorations: set[str] = set()
    for index, plan in enumerate(cut_plans):
        if not isinstance(plan, dict):
            raise TypeError(f"Cut plan {index} must be a mapping.")
        loop_id = loop_order[index]
        port = plan.get("candidate_break_port")
        if not isinstance(port, dict):
            raise ValueError(f"Cut plan {loop_id!r} has no candidate feedback port.")
        if plan.get("loop_id") != loop_id:
            raise ValueError(f"Cut plan order mismatch at index {index}: expected {loop_id!r}.")
        if port.get("port_id") != f"FB_{loop_id}":
            raise ValueError(f"Cut plan port does not identify loop {loop_id!r}.")
        # Bind the proposed cut to the topology audit's immutable manifest
        # inventory. Checking a port only against itself would allow a caller
        # to replace its branches while retaining the same FB_* identifier.
        manifest_ports = manifest.get("ports")
        if not isinstance(manifest_ports, list) or len(manifest_ports) != len(loop_order):
            raise ValueError("Manifest physical feedback-port inventory is incomplete.")
        manifest_port = manifest_ports[index]
        branches = port.get("branches")
        physical_elements = (
            manifest_port.get("physical_branch_elements")
            if isinstance(manifest_port, dict) else None
        )
        if (
            not isinstance(manifest_port, dict)
            or manifest_port.get("loop_id") != loop_id
            or not isinstance(branches, list)
            or not isinstance(physical_elements, list)
            or manifest_port.get("port_index") != index
            or not isinstance(manifest_port.get("positive_terminal"), str)
            or not isinstance(manifest_port.get("negative_terminal"), str)
            or not isinstance(port.get("terminal_positive"), str)
            or not isinstance(port.get("terminal_negative"), str)
            or port["terminal_positive"].casefold()
            != manifest_port["positive_terminal"].casefold()
            or port["terminal_negative"].casefold()
            != manifest_port["negative_terminal"].casefold()
            or len(branches) != len(physical_elements)
        ):
            raise ValueError(
                f"Candidate break port differs from manifest physical branch inventory for loop {loop_id!r}."
            )
        for branch, physical in zip(branches, physical_elements):
            if (
                not isinstance(branch, dict)
                or not isinstance(physical, dict)
                or any(
                    not isinstance(branch.get(field), str)
                    or not isinstance(physical.get(field), str)
                    or branch[field].casefold() != physical[field].casefold()
                    for field in ("reference", "kind", "node_a", "node_b")
                )
            ):
                raise ValueError(
                    f"Candidate break port differs from manifest physical branch inventory for loop {loop_id!r}."
                )
        interrupted = plan.get("interrupted_element_references")
        restoration = plan.get("dc_restoration")
        if not isinstance(interrupted, list):
            raise TypeError(f"Cut plan {loop_id!r} interrupted references must be a list.")
        if any(not isinstance(item, str) or not item for item in interrupted):
            raise TypeError(f"Cut plan {loop_id!r} contains invalid element references.")
        folded = [item.casefold() for item in interrupted]
        if len(set(folded)) != len(folded):
            raise ValueError(f"Cut plan {loop_id!r} contains duplicate element references.")
        overlap = seen_elements.intersection(folded)
        if overlap:
            raise ValueError(f"Feedback elements are reused across cut plans: {sorted(overlap)}.")
        seen_elements.update(folded)
        if not isinstance(restoration, dict) or not isinstance(restoration.get("reference"), str):
            raise ValueError(f"Cut plan {loop_id!r} has no named DC restoration resistor.")
        restore_ref = restoration["reference"].casefold()
        if restore_ref in seen_restorations or restore_ref in seen_elements:
            raise ValueError(f"DC restoration reference {restoration['reference']!r} is reused across ports.")
        seen_restorations.add(restore_ref)
        validated.append(validate_vendor_tia_feedback_cut_plan(
            port, interrupted, restoration, deck_text=deck_text
        ))

    if seen_elements.intersection(seen_restorations):
        raise ValueError("A DC restoration reference collides with a feedback element reference.")
    return {
        "schema": "n2s.vendor-tia-multiport-feedback-cut-plan-validation/v1",
        "valid": True,
        "structural_validation_passed": True,
        "status": "structural_feedback_cut_plan_validated",
        "electrical_qualification_status": "not_performed",
        "qualification_scope": "structural_topology_only",
        "dimension": len(loop_order),
        "loop_order": list(loop_order),
        "validated_loop_ids": list(loop_order),
        "total_interrupted_element_count": sum(item["interrupted_element_count"] for item in validated),
        "deck_topology_checked": deck_text is not None,
        "per_port": validated,
        "dc_operating_point_verified": False,
        "injection_topology_generated": False,
        "injection_source_polarity_verified": False,
        "probe_mapping_verified": False,
        "non_injected_loop_terminations_verified": False,
        "sequential_neutralization_verified": False,
        "return_ratio_matrix_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
        "remaining_validation_gates": [
            "matched_dc_operating_point_for_every_excitation",
            "verified_source_current_sign_and_probe_orientation",
            "all_non_injected_feedback_ports_properly_terminated",
            "sequential_neutralization_topology_verified",
            "all_loops_nulled_base_stability_verified",
            "coupled_stable_and_unstable_reference_matrix_recovered",
        ],
        "interpretation": (
            "This result validates only the proposed physical branch cuts and "
            "declared DC-restoration resistor topology. It does not generate "
            "injection sources, verify source/probe orientation, measure return "
            "ratios, prove sequential neutralization or establish the stability "
            "of the all-loops-nulled circuit."
        ),
    }

def generate_vendor_tia_multiport_voltage_injection_cut_decks(
    deck_text: str,
    deck_report: dict[str, Any],
    *,
    dc_restoration_resistance_ohm: float = 1e9,
    ac_injection_voltage_v: float = 1.0,
) -> dict[str, Any]:
    """Generate one independent voltage-cut deck for each audited feedback loop.

    This ordered batch does not compose the cuts into one sequentially nulled
    circuit. Other-loop termination, paired current injection, operating-point
    equivalence, return-ratio extraction and stability remain unverified.
    """
    audit = audit_vendor_tia_feedback_topology(deck_text, deck_report)
    manifest = audit.get("multiport_experiment_manifest")
    if not isinstance(manifest, dict):
        raise ValueError("Fresh topology audit did not produce a multiport manifest.")
    manifest_validation = validate_vendor_tia_feedback_manifest_against_audit(
        deck_text, deck_report, manifest
    )
    loop_order = manifest.get("loop_order")
    if (
        not isinstance(loop_order, list)
        or not loop_order
        or any(not isinstance(item, str) or not item for item in loop_order)
        or len(loop_order) != len(set(loop_order))
        or len(loop_order) != len(audit.get("loops", []))
    ):
        raise ValueError("Audited multiport manifest has an invalid loop order.")

    candidates = []
    for index, loop_id in enumerate(loop_order):
        candidate_deck, candidate_report = generate_vendor_tia_voltage_injection_cut_deck(
            deck_text,
            deck_report,
            loop_id,
            dc_restoration_resistance_ohm=dc_restoration_resistance_ohm,
            ac_injection_voltage_v=ac_injection_voltage_v,
        )
        if (
            candidate_report.get("loop_id") != loop_id
            or candidate_report.get("remaining_feedback_ports_unchanged") is not True
        ):
            raise ValueError(f"Candidate for loop {loop_id!r} violates the audited loop contract.")
        candidates.append({
            "sequence_index": index,
            "loop_id": loop_id,
            "deck_text": candidate_deck,
            "report": candidate_report,
            "previously_neutralized_loops": [],
            "remaining_loops_termination_status": "not_verified",
            "sequential_neutralization_verified": False,
        })

    return {
        "schema": "n2s.vendor-tia-multiport-voltage-injection-candidates/v1",
        "dimension": len(candidates),
        "loop_order": list(loop_order),
        "manifest_validation": manifest_validation,
        "candidates": candidates,
        "candidate_decks_generated": True,
        "simulations_performed": False,
        "paired_current_injection_decks_generated": False,
        "sequential_neutralization_verified": False,
        "return_ratio_matrix_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
        "interpretation": (
            "One independent cut candidate was generated for each audited feedback "
            "port. These are not combined sequential experiments; remaining-loop "
            "termination, paired current injection, bias matching, return-ratio "
            "extraction and stability have not been validated."
        ),
    }


def validate_vendor_tia_feedback_manifest_against_audit(
    deck_text: str,
    deck_report: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify an experiment manifest's ordered physical ports against a fresh deck audit.

    This is topology inventory validation only. It does not instrument the
    circuit, verify loop neutralization, or establish return ratios/stability.
    """
    audit = audit_vendor_tia_feedback_topology(deck_text, deck_report)
    actual = audit.get("multiport_experiment_manifest")
    if not isinstance(manifest, dict) or manifest.get("schema") != (
        "n2s.vendor-tia-feedback-experiment-manifest/v1"
    ):
        raise ValueError("manifest must use the supported vendor-TIA feedback schema.")
    if not isinstance(actual, dict):
        raise ValueError("Fresh topology audit did not produce a multiport manifest.")
    if manifest.get("dimension") != actual.get("dimension"):
        raise ValueError("Manifest dimension differs from the audited feedback-port count.")
    if manifest.get("loop_order") != actual.get("loop_order"):
        raise ValueError("Manifest loop order differs from the audited feedback-port order.")
    if manifest.get("ports") != actual.get("ports"):
        raise ValueError("Manifest physical port inventory differs from the audited deck.")
    if manifest.get("sequential_neutralization_order") != actual.get(
        "sequential_neutralization_order"
    ):
        raise ValueError("Manifest sequential order differs from the audited topology plan.")
    if manifest.get("required_validation_gates") != actual.get("required_validation_gates"):
        raise ValueError("Manifest validation gates differ from the audited topology contract.")
    return {
        "schema": "n2s.vendor-tia-feedback-manifest-audit-validation/v1",
        "valid": True,
        "status": "topology_inventory_matches",
        "dimension": actual["dimension"],
        "loop_order": list(actual["loop_order"]),
        "physical_port_count": len(actual["ports"]),
        "physical_branch_count": sum(
            len(port["physical_branch_elements"]) for port in actual["ports"]
        ),
        "injection_source_pairs_designed": False,
        "return_ratio_matrix_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "The supplied manifest exactly matches a fresh topology audit. "
            "This verifies inventory/order consistency only, not injection "
            "validity, loop gain, neutralization, or stability."
        ),
    }


def evaluate_vendor_tia_feedback_manifest_readiness(
    manifest: dict[str, Any],
    validation_evidence: dict[str, bool],
) -> dict[str, Any]:
    """Fail-closed readiness gate for a vendor-TIA feedback experiment plan.

    This checks that every required gate has an explicit True evidence flag.
    It does not itself generate/inspect SPICE topology or validate the evidence;
    callers remain responsible for deriving each flag from independent checks.
    """
    if not isinstance(manifest, dict):
        raise TypeError("manifest must be a dictionary.")
    if not isinstance(validation_evidence, dict):
        raise TypeError("validation_evidence must be a dictionary.")
    if manifest.get("schema") != "n2s.vendor-tia-feedback-experiment-manifest/v1":
        raise ValueError("Unsupported vendor-TIA feedback manifest schema.")
    required = manifest.get("required_validation_gates")
    if not isinstance(required, list) or not required or any(
        not isinstance(item, str) or not item for item in required
    ):
        raise ValueError("Manifest must declare non-empty validation gate names.")
    if len(set(required)) != len(required):
        raise ValueError("Manifest validation gate names must be unique.")
    missing = [name for name in required if name not in validation_evidence]
    failed = [name for name in required if validation_evidence.get(name) is not True]

    # Evidence flags cannot promote a manifest that still declares its physical
    # experiment unresolved. Keep this validator intentionally fail-closed: the
    # caller must first replace every planning placeholder with reviewed artifacts.
    structural_failures: list[str] = []
    dimension = manifest.get("dimension")
    ports = manifest.get("ports")
    sequence = manifest.get("sequential_neutralization_order")
    if type(dimension) is not int or dimension <= 0:
        structural_failures.append("manifest_dimension_is_invalid")
    if not isinstance(ports, list) or len(ports) != dimension:
        structural_failures.append("manifest_port_inventory_is_incomplete")
    else:
        seen_ids: set[str] = set()
        injection_pairs: list[str] = []
        ratio_columns: list[str] = []
        for port in ports:
            if not isinstance(port, dict):
                structural_failures.append("manifest_port_entry_is_invalid")
                continue
            loop_id = port.get("loop_id")
            if not isinstance(loop_id, str) or not loop_id or loop_id in seen_ids:
                structural_failures.append("manifest_loop_ids_are_missing_or_duplicated")
            else:
                seen_ids.add(loop_id)
            if not isinstance(port.get("physical_branch_elements"), list) or not port["physical_branch_elements"]:
                structural_failures.append(f"{loop_id or 'unknown'}:physical_branch_inventory_missing")
            injection_pair = port.get("injection_source_pair")
            if isinstance(injection_pair, str) and injection_pair and injection_pair != "not_designed":
                injection_pairs.append(injection_pair)
            ratio_column = port.get("return_ratio_column")
            if isinstance(ratio_column, str) and ratio_column and ratio_column != "not_extracted":
                ratio_columns.append(ratio_column)
            for field, unresolved in (
                ("injection_source_pair", "not_designed"),
                ("source_polarity", "not_validated"),
                ("probe_mapping", "not_validated"),
                ("return_ratio_column", "not_extracted"),
            ):
                if port.get(field) == unresolved:
                    structural_failures.append(f"{loop_id or 'unknown'}:{field}_unresolved")
            if port.get("dc_restoration_required") is not True:
                structural_failures.append(f"{loop_id or 'unknown'}:dc_restoration_contract_missing")
            if port.get("non_injected_loops_must_remain_terminated") is not True:
                structural_failures.append(f"{loop_id or 'unknown'}:termination_contract_missing")
        if len(injection_pairs) == dimension and len(set(injection_pairs)) != dimension:
            structural_failures.append("manifest_injection_source_pairs_are_not_unique")
        if len(ratio_columns) == dimension and len(set(ratio_columns)) != dimension:
            structural_failures.append("manifest_return_ratio_columns_are_not_unique")
    loop_order = manifest.get("loop_order")
    if (
        not isinstance(loop_order, list)
        or len(loop_order) != dimension
        or any(not isinstance(item, str) or not item for item in loop_order)
        or len(set(loop_order)) != dimension
    ):
        structural_failures.append("manifest_loop_order_is_invalid")
    elif isinstance(ports, list) and all(isinstance(port, dict) for port in ports):
        if [port.get("loop_id") for port in ports] != loop_order:
            structural_failures.append("manifest_port_order_does_not_match_loop_order")
    if not isinstance(sequence, list) or len(sequence) != dimension:
        structural_failures.append("manifest_sequential_order_is_incomplete")
    else:
        for index, step in enumerate(sequence):
            if not isinstance(step, dict):
                structural_failures.append(f"sequence_step_{index}_is_invalid")
                continue
            expected_loop = loop_order[index] if isinstance(loop_order, list) and index < len(loop_order) else None
            if (
                step.get("step") != index
                or step.get("measured_loop") != expected_loop
                or step.get("previously_neutralized_loops") != loop_order[:index]
                or step.get("remaining_loops_terminated") != loop_order[index + 1:]
                or step.get("deck_topology_verified") is not True
            ):
                structural_failures.append(f"sequence_step_{index}_is_not_topology_verified")
    if manifest.get("status") == "planning_only":
        structural_failures.append("manifest_status_is_planning_only")
    if manifest.get("return_ratio_matrix_extracted") is not True:
        structural_failures.append("return_ratio_matrix_not_extracted")
    ready = not missing and not failed and not structural_failures
    return {
        "schema": "n2s.vendor-tia-feedback-manifest-readiness/v1",
        "ready": ready,
        "status": "ready_for_independent_review" if ready else "planning_only",
        "required_gate_count": len(required),
        "satisfied_gate_count": sum(validation_evidence.get(name) is True for name in required),
        "missing_evidence": missing,
        "unsatisfied_gates": failed,
        "structural_failures": structural_failures,
        "extra_evidence_keys": sorted(set(validation_evidence) - set(required)),
        "interpretation": (
            "All evidence flags are explicit True and the manifest no longer contains "
            "unresolved planning placeholders. This is still a readiness bookkeeping "
            "result, not proof that the evidence is correct."
            if ready else
            "Evidence flags or manifest structure remain incomplete; the plan must "
            "remain planning_only."
        ),
    }

import hashlib
import math
import re
from pathlib import Path
from pathlib import Path
from typing import Any

import numpy as np

from n2s.backend.spice import run_ngspice

from .pcb_network import _spice_safe_node


def generate_vendor_opamp_distributed_copper_tia_deck(
    design: dict[str, Any],
    bus_network: dict[str, Any],
    route_report: dict[str, Any],
    input_vector: list[float] | tuple[float, ...] | np.ndarray,
    model_file: str,
    subcircuit_name: str,
    *,
    instance_pin_order: tuple[str, ...] = ("inp", "inn", "vplus", "vminus", "out"),
    input_voltage_scale_v: float = 1e-4,
    input_driver_resistance_ohm: float = 0.1,
    supply_positive_v: float = 2.5,
    supply_negative_v: float = -2.5,
    feedback_resistance_ohm: float = 100.0,
    feedback_capacitance_f: float = 1e-12,
    output_load_resistance_ohm: float = 10e3,
    differential_load_resistance_ohm: float = 10e3,
    ac_input_voltage_scale_v: float = 1e-4,
    transient_peak_input_scale_v: float = 1e-4,
    transient_delay_s: float = 1e-6,
    transient_rise_time_s: float = 1e-9,
    transient_fall_time_s: float = 1e-9,
    transient_width_s: float = 5e-6,
    transient_period_s: float = 10e-6,
    transient_stop_s: float = 50e-6,
    transient_step_s: float = 10e-9,
    temperature_c: float | None = None,
    copper_tempco_per_c: float = 0.00393,
) -> tuple[str, dict[str, Any]]:
    """Build one vendor-model TIA per polarity/row around routed copper.

    The matrix sources drive the actual input bus trunks through finite driver
    resistances. Matrix traces, bus branches/trunks and partial via barrels
    remain explicit resistors. Each positive/negative output bus terminates at
    a vendor subcircuit TIA with an explicit pin mapping, supplies, feedback
    network and output load.

    AC and transient analyses exercise the complete supplied matrix/vector
    operating point. They are not loop-gain measurements and do not establish
    phase margin or stability.
    """
    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    rows, columns = map(int, design["matrix_shape"])
    if vector.size != columns or not np.all(np.isfinite(vector)):
        raise ValueError("input_vector must contain one finite value per matrix column.")
    if bus_network.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported bus resistance network schema.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", subcircuit_name):
        raise ValueError("subcircuit_name must be a simple SPICE identifier.")
    allowed_pins = {"inp", "inn", "vplus", "vminus", "out"}
    if len(instance_pin_order) != 5 or set(instance_pin_order) != allowed_pins:
        raise ValueError("instance_pin_order must contain inp, inn, vplus, vminus and out exactly once.")

    model_path = Path(model_file).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Op-amp SPICE model not found: {model_path}")
    model_include = model_path.as_posix()
    if any(char in model_include for char in ('"', "\n", "\r")):
        raise ValueError("Model path cannot contain quotes or line breaks.")
    model_text = model_path.read_text(encoding="utf-8", errors="replace")
    declarations = []
    model_lines = model_text.splitlines()
    line_index = 0
    while line_index < len(model_lines):
        line = model_lines[line_index].lstrip()
        line_index += 1
        if not line or line.startswith("*") or not re.match(r"\.subckt\s+", line, re.IGNORECASE):
            continue
        declaration = line.split("$", 1)[0].strip()
        while line_index < len(model_lines):
            continuation = model_lines[line_index].lstrip()
            if not continuation.startswith("+"):
                break
            line_index += 1
            continuation = continuation[1:].split("$", 1)[0].strip()
            declaration = f"{declaration} {continuation}".strip()
        tokens = declaration.split()
        if len(tokens) >= 2:
            declarations.append((tokens[1], " ".join(tokens[2:])))
    matching_declarations = [
        pins for name, pins in declarations if name.casefold() == subcircuit_name.casefold()
    ]
    if len(matching_declarations) != 1:
        raise ValueError(
            f"Model must declare subcircuit {subcircuit_name!r} exactly once."
        )
    declared_pins = matching_declarations[0].split()
    params_index = next(
        (index for index, token in enumerate(declared_pins) if token.casefold() == "params:"),
        len(declared_pins),
    )
    declared_pins = declared_pins[:params_index]
    if len(declared_pins) != 5:
        raise ValueError(
            f"Subcircuit {subcircuit_name!r} must declare exactly five signal/supply pins."
        )
    if len({pin.casefold() for pin in declared_pins}) != 5:
        raise ValueError(
            f"Subcircuit {subcircuit_name!r} must declare five distinct pins."
        )

    numeric = {
        "input_voltage_scale_v": input_voltage_scale_v,
        "input_driver_resistance_ohm": input_driver_resistance_ohm,
        "supply_positive_v": supply_positive_v,
        "supply_negative_v": supply_negative_v,
        "feedback_resistance_ohm": feedback_resistance_ohm,
        "feedback_capacitance_f": feedback_capacitance_f,
        "output_load_resistance_ohm": output_load_resistance_ohm,
        "differential_load_resistance_ohm": differential_load_resistance_ohm,
        "ac_input_voltage_scale_v": ac_input_voltage_scale_v,
        "transient_peak_input_scale_v": transient_peak_input_scale_v,
        "transient_delay_s": transient_delay_s,
        "transient_rise_time_s": transient_rise_time_s,
        "transient_fall_time_s": transient_fall_time_s,
        "transient_width_s": transient_width_s,
        "transient_period_s": transient_period_s,
        "transient_stop_s": transient_stop_s,
        "transient_step_s": transient_step_s,
        "copper_tempco_per_c": copper_tempco_per_c,
    }
    for name, value in numeric.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    for name in (
        "input_voltage_scale_v", "supply_positive_v", "feedback_resistance_ohm",
        "output_load_resistance_ohm", "differential_load_resistance_ohm",
        "ac_input_voltage_scale_v", "transient_peak_input_scale_v",
        "transient_rise_time_s", "transient_fall_time_s", "transient_width_s",
        "transient_period_s", "transient_stop_s", "transient_step_s",
    ):
        if numeric[name] <= 0:
            raise ValueError(f"{name} must be positive.")
    if input_driver_resistance_ohm < 0 or feedback_capacitance_f < 0 or transient_delay_s < 0:
        raise ValueError("Driver resistance, feedback capacitance and transient delay cannot be negative.")
    if supply_negative_v >= 0 or supply_negative_v >= supply_positive_v:
        raise ValueError("supply_negative_v must be negative and below the positive rail.")
    if copper_tempco_per_c < 0:
        raise ValueError("copper_tempco_per_c cannot be negative.")
    if transient_width_s + transient_rise_time_s + transient_fall_time_s >= transient_period_s:
        raise ValueError("Transient pulse width and edges must fit within its period.")
    if transient_step_s >= transient_stop_s or transient_delay_s >= transient_stop_s:
        raise ValueError("Transient step and delay must be smaller than stop time.")

    reference_temperature_c = float(bus_network["stackup_assumption"]["temperature_c"])
    if not math.isfinite(reference_temperature_c):
        raise ValueError("Bus stackup reference temperature must be finite.")
    simulation_temperature_c = reference_temperature_c if temperature_c is None else float(temperature_c)
    if not math.isfinite(simulation_temperature_c):
        raise ValueError("temperature_c must be finite.")
    copper_temperature_factor = 1.0 + copper_tempco_per_c * (simulation_temperature_c - reference_temperature_c)
    if copper_temperature_factor <= 0:
        raise ValueError("Temperature and copper tempco produce a non-positive resistance scale.")

    trunk_elements = [
        element for element in bus_network["elements"]
        if element.get("role") == "trunk"
    ]
    expected_nets = {
        *(f"VIN_{col}" for col in range(columns)),
        *(f"SUM_{pol}_{row}" for row in range(rows) for pol in ("P", "N")),
    }
    trunks_by_net: dict[str, list[dict[str, Any]]] = {}
    for element in trunk_elements:
        trunks_by_net.setdefault(element["net"], []).append(element)
    if set(trunks_by_net) != expected_nets:
        raise ValueError("Bus network does not contain exactly the expected input and output trunks.")

    # The network builder splits each shared trunk into series resistors at
    # branch junctions. Validate the resulting path per net rather than
    # incorrectly requiring one resistor element per logical trunk.
    trunk_node: dict[str, str] = {}
    for net, elements in trunks_by_net.items():
        references = [element["reference"] for element in elements]
        edges = [
            frozenset((element["node_a"], element["node_b"]))
            for element in elements
        ]
        if len(references) != len(set(references)) or len(edges) != len(set(edges)):
            raise ValueError("Bus network contains duplicate trunk elements.")
        adjacency: dict[str, set[str]] = {}
        for element in elements:
            a, b = element["node_a"], element["node_b"]
            if a == b:
                raise ValueError("Bus trunk contains a zero-length electrical segment.")
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
        endpoints = [node for node, neighbors in adjacency.items() if len(neighbors) == 1]
        if len(endpoints) != 2 or any(len(neighbors) > 2 for neighbors in adjacency.values()):
            raise ValueError(f"Bus trunk {net} must form one unbranched connected path.")
        reached = set()
        pending = [endpoints[0]]
        while pending:
            node = pending.pop()
            if node in reached:
                continue
            reached.add(node)
            pending.extend(adjacency[node] - reached)
        if reached != set(adjacency):
            raise ValueError(f"Bus trunk {net} contains disconnected segments.")
        trunk_node[net] = elements[0]["node_a"]

    expected_pads = {
        pad["pad_id"]
        for route in route_report["routes"]
        for pad in route["terminals"]
    }
    modeled_pad_list = [
        element["node_a"].removeprefix("PAD:")
        for element in bus_network["elements"]
        if element.get("kind") == "via_barrel_segment"
        and element.get("node_a", "").startswith("PAD:")
    ]
    if len(modeled_pad_list) != len(set(modeled_pad_list)) or expected_pads != set(modeled_pad_list):
        raise ValueError("Bus via network must connect every matrix endpoint pad exactly once.")

    cell_entries = design["cells"]
    cells = {
        (int(cell["output_index"]), int(cell["input_index"])): cell
        for cell in cell_entries
    }
    expected_cells = {(row, col) for row in range(rows) for col in range(columns)}
    if len(cells) != len(cell_entries) or set(cells) != expected_cells:
        raise ValueError("Missing or duplicate matrix cells.")

    lines = [
        "* N2S vendor op-amp + distributed PCB copper TIA characterization.",
        "* Verify model pin order, supply range and operating limits against its datasheet.",
        "* Closed-loop AC/transient response only; no loop-gain or phase-margin claim.",
        f'.include "{model_include}"',
        ".option numdgt=12",
        f".temp {simulation_temperature_c:.12g}",
        f"VCC VCC 0 DC {supply_positive_v:.12g}",
        f"VEE VEE 0 DC {supply_negative_v:.12g}",
        "",
    ]

    for col, value in enumerate(vector):
        trunk = _spice_safe_node(trunk_node[f"VIN_{col}"])
        source = f"SRC_{col}"
        pulse_value = transient_peak_input_scale_v * float(value)
        ac_value = ac_input_voltage_scale_v * float(value)
        lines.append(
            f"V_IN_{col} {source} 0 DC {input_voltage_scale_v * float(value):.12g} "
            f"AC {ac_value:.12g} PULSE(0 {pulse_value:.12g} "
            f"{transient_delay_s:.12g} {transient_rise_time_s:.12g} "
            f"{transient_fall_time_s:.12g} {transient_width_s:.12g} "
            f"{transient_period_s:.12g})"
        )
        if input_driver_resistance_ohm:
            lines.append(f"R_DRV_{col} {source} {trunk} {input_driver_resistance_ohm:.12g}")
        else:
            lines.append(f"V_LINK_{col} {source} {trunk} DC 0")
    lines.append("")

    for element in bus_network["elements"]:
        resistance = float(element["resistance_ohm"])
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError("Bus network contains a non-positive or non-finite resistance.")
        resistance *= copper_temperature_factor
        lines.append(
            f"{element['reference']} {_spice_safe_node(element['node_a'])} "
            f"{_spice_safe_node(element['node_b'])} {resistance:.12g}"
        )

    for row in range(rows):
        for col in range(columns):
            cell = cells[(row, col)]
            for polarity, prefix in (("positive", "P"), ("negative", "N")):
                route_id = f"R{row}_C{col}_{prefix}"
                resistance = float(cell[polarity]["actual_resistance_ohm"])
                if not math.isfinite(resistance) or resistance <= 0:
                    raise ValueError(f"Invalid matrix resistance for {route_id}.")
                resistance *= copper_temperature_factor
                lines.append(
                    f"R_{prefix}_{row}_{col} "
                    f"{_spice_safe_node('PAD:' + route_id + '_IN')} "
                    f"{_spice_safe_node('PAD:' + route_id + '_OUT')} {resistance:.12g}"
                )

    for row in range(rows):
        for polarity in ("P", "N"):
            summing = _spice_safe_node(trunk_node[f"SUM_{polarity}_{row}"])
            output = f"OUT_{polarity}_{row}"
            actual_nodes = {
                "inp": "0",
                "inn": summing,
                "vplus": "VCC",
                "vminus": "VEE",
                "out": output,
            }
            ordered_nodes = " ".join(actual_nodes[pin] for pin in instance_pin_order)
            lines.append(f"XU_{polarity}_{row} {ordered_nodes} {subcircuit_name}")
            lines.append(f"R_FB_{polarity}_{row} {output} {summing} {feedback_resistance_ohm:.12g}")
            if feedback_capacitance_f:
                lines.append(f"C_FB_{polarity}_{row} {output} {summing} {feedback_capacitance_f:.12g}")
            lines.append(f"R_LOAD_{polarity}_{row} {output} 0 {output_load_resistance_ohm:.12g}")

        lines.append(
            f"B_DIFF_{row} OUT_DIFF_{row} 0 V = "
            f"{{V(OUT_N_{row}) - V(OUT_P_{row})}}"
        )
        lines.append(
            f"R_DIFF_LOAD_{row} OUT_DIFF_{row} 0 {differential_load_resistance_ohm:.12g}"
        )

    lines.extend(["", ".control", "set noaskquit", "op"])
    for row in range(rows):
        lines.append(f"print v(OUT_DIFF_{row})")
    lines.append("ac dec 100 1 100Meg")
    for row in range(rows):
        lines.extend([
            f"let tia_mag_{row} = mag(v(OUT_DIFF_{row}))",
            f"let tia_db_{row} = db(v(OUT_DIFF_{row}))",
            f"wrdata vendor_network_ac_response_{row}.csv frequency tia_mag_{row} tia_db_{row}",
        ])
    lines.append(f"tran {transient_step_s:.12g} {transient_stop_s:.12g}")
    for row in range(rows):
        lines.append(
            f"wrdata vendor_network_transient_response_{row}.csv time v(OUT_DIFF_{row})"
        )
    lines.extend(["quit", ".endc", ".end", ""])

    return "\n".join(lines), {
        "schema": "n2s.vendor-opamp-distributed-copper-tia/v1",
        "model_file": str(model_path),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "model_size_bytes": model_path.stat().st_size,
        "subcircuit_name": subcircuit_name,
        "instance_pin_order": list(instance_pin_order),
        "model_pin_order": list(declared_pins),
        "matrix_shape": [rows, columns],
        "matrix_resistor_count": 2 * rows * columns,
        "bus_trace_resistor_count": bus_network["bus_trace_element_count"],
        "via_barrel_resistor_count": bus_network["via_element_count"],
        "bus_network_resistor_count": bus_network["element_count"],
        "input_driver_resistor_count": columns if input_driver_resistance_ohm else 0,
        "vendor_tia_channel_count": 2 * rows,
        "output_nodes": [f"OUT_DIFF_{row}" for row in range(rows)],
        "parameters": {
            **{name: float(value) for name, value in numeric.items()},
            "temperature_c": simulation_temperature_c,
            "reference_temperature_c": reference_temperature_c,
            "copper_temperature_factor": copper_temperature_factor,
        },
        "analyses": ["operating_point", "closed_loop_ac_1hz_to_100mhz", "transient_pulse"],
        "outputs": {
            "ac": [f"vendor_network_ac_response_{row}.csv" for row in range(rows)],
            "transient": [f"vendor_network_transient_response_{row}.csv" for row in range(rows)],
        },
        "included_effects": [
            "geometry-derived matrix copper resistors",
            "distributed bus branch and trunk resistance",
            "partial through-via barrel resistance",
            "finite input-driver resistance",
            "supplied vendor op-amp subcircuit on every positive/negative TIA channel",
            "feedback resistance and capacitance",
            "output loading",
        ],
        "limitations": [
            "The supplied model pin order, supply rails and operating limits require datasheet verification.",
            "Closed-loop AC and transient response do not establish loop gain, phase margin or stability.",
            "Noise, corners, thermal behavior, field-solver parasitics and physical board measurements are not included.",
            "The bus stackup and via plating values remain provisional geometry assumptions.",
            "Copper temperature scaling uses a linear coefficient; it does not model self-heating or thermal gradients.",
        ],
        "simulation_performed": False,
    }


def generate_vendor_tia_corner_decks(
    design: dict[str, Any], bus_network: dict[str, Any], route_report: dict[str, Any],
    input_vector: list[float] | tuple[float, ...] | np.ndarray, model_file: str,
    subcircuit_name: str, corner_cases: list[dict[str, Any]], *,
    base_parameters: dict[str, Any] | None = None,
    instance_pin_order: tuple[str, ...] = ("inp", "inn", "vplus", "vminus", "out"),
) -> dict[str, Any]:
    """Generate independent vendor-TIA decks for caller-defined parameter corners.

    Each corner has a unique simple identifier and an overrides mapping.
    Only electrical parameters explicitly supported by the deck generator are
    accepted. This creates decks; it does not run ngspice or qualify stability.
    """
    allowed = {
        "input_voltage_scale_v", "input_driver_resistance_ohm",
        "supply_positive_v", "supply_negative_v", "feedback_resistance_ohm",
        "feedback_capacitance_f", "output_load_resistance_ohm",
        "differential_load_resistance_ohm", "ac_input_voltage_scale_v",
        "temperature_c", "copper_tempco_per_c",
        "transient_peak_input_scale_v", "transient_delay_s",
        "transient_rise_time_s", "transient_fall_time_s", "transient_width_s",
        "transient_period_s", "transient_stop_s", "transient_step_s",
    }
    if not isinstance(corner_cases, list) or not corner_cases:
        raise ValueError("corner_cases must be a non-empty list.")
    common = dict(base_parameters or {})
    unknown_common = set(common) - allowed
    if unknown_common:
        raise ValueError(f"Unsupported base corner parameters: {sorted(unknown_common)}.")
    if not isinstance(instance_pin_order, tuple):
        raise ValueError("instance_pin_order must be a tuple.")
    seen: set[str] = set()
    generated = []
    for index, corner in enumerate(corner_cases):
        if not isinstance(corner, dict):
            raise ValueError(f"Corner at index {index} must be a mapping.")
        name, overrides = corner.get("name"), corner.get("overrides", {})
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name):
            raise ValueError(f"Corner at index {index} needs a simple unique name.")
        if name in seen:
            raise ValueError(f"Duplicate corner name: {name}.")
        seen.add(name)
        if not isinstance(overrides, dict):
            raise ValueError(f"Corner {name} overrides must be a mapping.")
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"Corner {name} has unsupported parameters: {sorted(unknown)}.")
        deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
            design, bus_network, route_report, input_vector, model_file, subcircuit_name,
            instance_pin_order=instance_pin_order, **{**common, **overrides},
        )
        generated.append({"name": name, "parameters": report["parameters"], "deck": deck, "report": report})
    return {
        "schema": "n2s.vendor-tia-parameter-corners/v1",
        "corner_count": len(generated), "simulation_performed": False,
        "interpretation": "Independent deck generation only; execute and analyze each deck with the intended vendor model.",
        "corners": generated,
    }


def simulate_vendor_tia_corner_decks(
    corner_decks: dict[str, Any], output_dir: str | Path,
) -> dict[str, Any]:
    """Execute generated vendor-TIA corner decks and verify their artifacts.

    Each corner runs in an isolated directory so ngspice logs and CSV outputs
    cannot overwrite one another. The supplied model must be available at the
    path embedded in each deck. A successful process and non-empty AC/transient
    CSV files are required; this is not a stability or hardware qualification.
    """
    if not isinstance(corner_decks, dict) or corner_decks.get("schema") != "n2s.vendor-tia-parameter-corners/v1":
        raise ValueError("corner_decks must be generated by generate_vendor_tia_corner_decks().")
    corners = corner_decks.get("corners")
    if not isinstance(corners, list) or not corners:
        raise ValueError("corner_decks must contain at least one corner.")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    results = []
    for corner in corners:
        if not isinstance(corner, dict):
            raise ValueError("Each corner result must be a mapping.")
        name, deck_text, report = corner.get("name"), corner.get("deck"), corner.get("report")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name) or name in seen:
            raise ValueError("Corner results must have unique simple names.")
        seen.add(name)
        if not isinstance(deck_text, str) or not deck_text.strip() or not isinstance(report, dict):
            raise ValueError(f"Corner {name} is missing its deck or report.")
        corner_dir = destination / name
        corner_dir.mkdir(parents=True, exist_ok=True)
        deck_path = corner_dir / "vendor_tia_corner.cir"
        deck_path.write_text(deck_text, encoding="utf-8")
        simulation = run_ngspice(deck_path, corner_dir)
        expected = list(report.get("outputs", {}).get("ac", [])) + list(report.get("outputs", {}).get("transient", []))
        artifacts = []
        for filename in expected:
            path = corner_dir / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Corner {name} did not produce expected non-empty artifact {filename}.")
            artifacts.append({"name": filename, "size_bytes": path.stat().st_size})
        results.append({
            "name": name, "parameters": corner.get("parameters", {}),
            "simulation": simulation, "artifacts": artifacts,
            "simulation_performed": simulation["simulation_performed"],
        })
    return {
        "schema": "n2s.vendor-tia-corner-simulation/v1",
        "corner_count": len(results), "simulation_performed": True,
        "results": results,
        "interpretation": "ngspice execution and output-file checks only; no loop stability, model validity, or physical qualification is established.",
    }

def audit_vendor_tia_feedback_topology(
    deck_text: str,
    deck_report: dict[str, Any],
) -> dict[str, Any]:
    """Inventory feedback ports and reject ambiguous or malformed SPICE topology.

    This audit deliberately accepts the generated deck's one-element-per-line
    subset of SPICE. It rejects continuation syntax and duplicate references,
    since silently skipping or overwriting either could produce a false map.
    """
    if not isinstance(deck_text, str) or not deck_text.strip():
        raise ValueError("deck_text must be a non-empty SPICE deck string.")
    if not isinstance(deck_report, dict) or deck_report.get("schema") != (
        "n2s.vendor-opamp-distributed-copper-tia/v1"
    ):
        raise ValueError("deck_report must describe a generated vendor distributed-copper TIA deck.")
    shape = deck_report.get("matrix_shape")
    if (
        not isinstance(shape, (list, tuple)) or len(shape) != 2
        or any(type(value) is not int or value <= 0 for value in shape)
    ):
        raise ValueError("deck_report matrix_shape must contain two positive integers.")
    rows, columns = shape
    pin_order = deck_report.get("instance_pin_order")
    roles = {"inp", "inn", "vplus", "vminus", "out"}
    if not isinstance(pin_order, list) or len(pin_order) != 5 or set(pin_order) != roles:
        raise ValueError("deck_report has an invalid five-pin instance mapping.")
    parameters = deck_report.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("deck_report parameters must be a mapping.")
    feedback_capacitance = parameters.get("feedback_capacitance_f")
    if (
        isinstance(feedback_capacitance, bool)
        or not isinstance(feedback_capacitance, (int, float))
        or not math.isfinite(float(feedback_capacitance))
        or feedback_capacitance < 0
    ):
        raise ValueError("deck_report feedback capacitance must be finite and non-negative.")
    model_file = deck_report.get("model_file")
    subcircuit_name = deck_report.get("subcircuit_name")
    if not isinstance(model_file, str) or not model_file:
        raise ValueError("deck_report must include the model_file used to generate the deck.")
    if not isinstance(subcircuit_name, str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", subcircuit_name
    ):
        raise ValueError("deck_report must include a valid subcircuit_name.")

    devices: dict[str, list[str]] = {}
    in_control = False
    for line_number, raw_line in enumerate(deck_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("*"):
            continue
        directive = line.casefold()
        if directive == ".control":
            if in_control:
                raise ValueError(f"Nested SPICE .control block at line {line_number}.")
            in_control = True
            continue
        if directive == ".endc":
            if not in_control:
                raise ValueError(f"SPICE .endc without .control at line {line_number}.")
            in_control = False
            continue
        if in_control:
            continue
        if line.startswith("+"):
            raise ValueError(
                f"Unsupported SPICE continuation at line {line_number}; "
                "the topology audit requires one element per line."
            )
        tokens = line.split()
        reference = tokens[0].casefold()
        if reference.startswith("."):
            # Preserve approved directive token rows so the required model
            # include can be validated after the deck scan.
            if reference not in {".include", ".option", ".temp", ".title", ".end", ".save", ".probe"}:
                raise ValueError(
                    f"Unsupported SPICE directive {tokens[0]!r} at line {line_number}."
                )
            if reference == ".include":
                if reference in devices:
                    raise ValueError("SPICE deck contains duplicate .include model directives.")
                devices[reference] = tokens
            continue
        if reference in devices:
            raise ValueError(f"Duplicate SPICE device reference {tokens[0]!r} at line {line_number}.")
        devices[reference] = tokens
    if in_control:
        raise ValueError("Unterminated SPICE .control block.")

    includes = [tokens for tokens in devices.values() if tokens[0].casefold() == ".include"]
    if len(includes) != 1 or len(includes[0]) != 2:
        raise ValueError("SPICE deck must contain exactly one simple .include model directive.")
    included_path = includes[0][1].strip('"')
    if Path(included_path).as_posix() != Path(model_file).as_posix():
        raise ValueError("SPICE model include does not match deck_report model_file.")

    model_path = Path(model_file).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(f"Op-amp model file recorded in report does not exist: {model_path}")
    declarations: list[tuple[str, str]] = []
    for line_number, raw_line in enumerate(
        model_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        line = raw_line.split("$", 1)[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not declarations:
                raise ValueError(
                    f"Subcircuit continuation at model line {line_number} has no declaration."
                )
            name, pins = declarations[-1]
            declarations[-1] = (name, f"{pins} {line[1:].strip()}")
            continue
        match = re.match(
            r"^\.subckt\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+?)\s*$",
            line,
            re.IGNORECASE,
        )
        if match:
            declarations.append((match.group(1), match.group(2)))
    matching = [
        pin_text for name, pin_text in declarations
        if name.casefold() == subcircuit_name.casefold()
    ]
    if len(matching) != 1:
        raise ValueError(f"Model must declare subcircuit {subcircuit_name!r} exactly once.")
    model_pins = matching[0].split()
    params_index = next(
        (index for index, token in enumerate(model_pins) if token.casefold() == "params:"),
        len(model_pins),
    )
    model_pins = model_pins[:params_index]
    if len(model_pins) != 5 or len({pin.casefold() for pin in model_pins}) != 5:
        raise ValueError("Audited amplifier model must declare exactly five distinct pins.")
    recorded_model_pins = deck_report.get("model_pin_order")
    if (
        not isinstance(recorded_model_pins, list)
        or [str(pin).casefold() for pin in recorded_model_pins]
        != [pin.casefold() for pin in model_pins]
    ):
        raise ValueError("Amplifier model pin declaration differs from the generated deck report.")
    expected_pin_map = {
        role.casefold(): pin.casefold()
        for role, pin in zip(pin_order, model_pins)
    }

    expected_feedback_refs = {
        f"r_fb_{polarity}_{row}".casefold()
        for row in range(rows) for polarity in ("P", "N")
    }
    if feedback_capacitance > 0:
        expected_feedback_refs.update({
            f"c_fb_{polarity}_{row}".casefold()
            for row in range(rows) for polarity in ("P", "N")
        })
    actual_feedback_resistors = {
        reference for reference in devices
        if reference.startswith("r_fb_")
    }
    actual_feedback_capacitors = {
        reference for reference in devices
        if reference.startswith("c_fb_")
    }
    actual_feedback_refs = actual_feedback_resistors | actual_feedback_capacitors
    missing_feedback = sorted(expected_feedback_refs - actual_feedback_refs)
    unexpected_feedback = sorted(actual_feedback_refs - expected_feedback_refs)
    if missing_feedback or unexpected_feedback:
        raise ValueError(
            "Feedback branch inventory does not exactly match the generated channels "
            f"(missing={missing_feedback}, unexpected={unexpected_feedback})."
        )

    loops = []
    for row in range(rows):
        for polarity in ("P", "N"):
            suffix = f"{polarity}_{row}"
            instance = devices.get(f"xu_{suffix}".casefold())
            resistor = devices.get(f"r_fb_{suffix}".casefold())
            load = devices.get(f"r_load_{suffix}".casefold())
            capacitor = devices.get(f"c_fb_{suffix}".casefold())
            if instance is None or resistor is None or load is None:
                raise ValueError(f"Missing op-amp, feedback resistor or load for loop {suffix}.")
            if len(instance) != 7 or instance[-1].casefold() != subcircuit_name.casefold():
                raise ValueError(f"Op-amp instance model does not match loop {suffix}.")
            # Map the actual instance terminals back to semantic pin roles.
            # The routed summing-node identifier is intentionally opaque; it
            # must be compared electrically, not guessed from a SUM_* label.
            instance_role_nodes = {
                role: instance[1 + index]
                for index, role in enumerate(pin_order)
            }
            output_node = instance_role_nodes["out"]
            summing_node = instance_role_nodes["inn"]
            if (
                instance_role_nodes["inp"].casefold() != "0"
                or instance_role_nodes["vplus"].casefold() != "vcc"
                or instance_role_nodes["vminus"].casefold() != "vee"
                or output_node.casefold() != f"out_{polarity}_{row}".casefold()
            ):
                raise ValueError(f"Op-amp pin mapping does not match loop {suffix} topology.")
            expected_feedback_nodes = [output_node.casefold(), summing_node.casefold()]
            if len(resistor) != 4 or [
                node.casefold() for node in resistor[1:3]
            ] != expected_feedback_nodes:
                raise ValueError(f"Feedback resistor endpoints do not match loop {suffix}.")
            if len(load) != 4 or [node.casefold() for node in load[1:3]] != [
                output_node.casefold(), "0"
            ]:
                raise ValueError(f"Output load endpoints do not match loop {suffix}.")
            if feedback_capacitance > 0:
                if capacitor is None or len(capacitor) != 4 or [
                    node.casefold() for node in capacitor[1:3]
                ] != expected_feedback_nodes:
                    raise ValueError(f"Feedback capacitor endpoints do not match loop {suffix}.")
            elif capacitor is not None:
                raise ValueError(f"Unexpected feedback capacitor found for loop {suffix}.")
            loops.append({
                "loop_id": suffix,
                "opamp_instance": instance[0],
                "opamp_model": instance[-1],
                "model_pin_map": dict(expected_pin_map),
                "opamp_output_node": output_node,
                "summing_node": summing_node,
                "feedback_resistor": resistor[0],
                "feedback_capacitor": None if capacitor is None else capacitor[0],
                "output_load": load[0],
                "feedback_branch_is_parallel_rc": capacitor is not None,
                "candidate_break_port": {
                    "port_id": f"FB_{suffix}",
                    "terminal_positive": output_node,
                    "terminal_negative": summing_node,
                    "branches": [
                        {
                            "reference": resistor[0],
                            "kind": "resistor",
                            "node_a": resistor[1],
                            "node_b": resistor[2],
                            "value_token": resistor[3],
                        },
                        *(
                            [{
                                "reference": capacitor[0],
                                "kind": "capacitor",
                                "node_a": capacitor[1],
                                "node_b": capacitor[2],
                                "value_token": capacitor[3],
                            }]
                            if capacitor is not None else []
                        ),
                    ],
                    "branch_is_parallel": capacitor is not None,
                    "dc_restoration_required": True,
                    "injection_method": "not_selected",
                    "return_ratio_measurement": "not_performed",
                    "cut_contract": {
                        "schema": "n2s.parallel-feedback-cut-contract/v1",
                        "terminal_order": ["positive", "negative"],
                        "positive_terminal": output_node,
                        "negative_terminal": summing_node,
                        "element_references": [
                            resistor[0],
                            *([capacitor[0]] if capacitor is not None else []),
                        ],
                        "element_kinds": [
                            "resistor",
                            *(["capacitor"] if capacitor is not None else []),
                        ],
                        "all_parallel_elements_must_be_interrupted": True,
                        "dc_operating_point_must_be_restored": True,
                        "series_injection_in_one_branch_is_insufficient": capacitor is not None,
                        "status": "topology_inventory_only",
                    },
                },
            })
    # Build the passive interconnect coupling graph with independent input
    # voltage sources nulled (ideal voltage sources become AC shorts). Keep
    # feedback and output-load resistors out of this graph: this is an
    # interconnect topology inventory, not a return-ratio calculation.
    coupling_adjacency: dict[str, list[dict[str, Any]]] = {}
    coupling_resistor_prefixes = ("R_P_", "R_N_", "RBUS_", "RVIA_", "R_DRV_")
    coupling_resistor_count = 0
    coupling_edges: list[dict[str, Any]] = []
    for tokens in devices.values():
        reference = tokens[0]
        if not reference.upper().startswith(coupling_resistor_prefixes):
            continue
        if len(tokens) != 4:
            raise ValueError(
                f"Coupling resistor {reference!r} must have exactly two nodes and one value."
            )
        try:
            resistance = float(tokens[3])
        except ValueError:
            raise ValueError(
                f"Coupling resistor {reference!r} must use a numeric resistance value."
            ) from None
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError(f"Coupling resistor {reference!r} must be positive and finite.")
        node_a, node_b = tokens[1], tokens[2]
        edge = {
            "reference": reference,
            "kind": "resistor",
            "resistance_ohm": resistance,
        }
        coupling_edges.append({"node_a": node_a, "node_b": node_b, **edge})
        coupling_adjacency.setdefault(node_a.casefold(), []).append(
            {"node": node_b, **edge}
        )
        coupling_adjacency.setdefault(node_b.casefold(), []).append(
            {"node": node_a, **edge}
        )
        coupling_resistor_count += 1

    nulled_input_sources = []
    ideal_input_links = []
    for tokens in devices.values():
        reference = tokens[0].upper()
        if not reference.startswith(("V_IN_", "V_LINK_")):
            continue
        if len(tokens) < 4:
            raise ValueError(
                f"Input source {tokens[0]!r} has an unsupported topology for AC source nulling."
            )
        if reference.startswith("V_IN_"):
            if tokens[2].casefold() != "0":
                raise ValueError(
                    f"Input source {tokens[0]!r} must return to ground for AC source nulling."
                )
            source_node, target_node = tokens[1], "0"
            nulled_input_sources.append(tokens[0])
        else:
            # A zero-ohm input-driver configuration uses an explicit 0 V
            # source between the signal source and the physical bus trunk.
            source_node, target_node = tokens[1], tokens[2]
            ideal_input_links.append(tokens[0])
        source_edge = {
            "reference": tokens[0],
            "kind": "ideal_voltage_source_ac_short",
            "resistance_ohm": 0.0,
        }
        coupling_edges.append({
            "node_a": source_node, "node_b": target_node, **source_edge
        })
        coupling_adjacency.setdefault(source_node.casefold(), []).append({
            "node": target_node, **source_edge,
        })
        coupling_adjacency.setdefault(target_node.casefold(), []).append({
            "node": source_node,
            "reference": tokens[0],
            "kind": "ideal_voltage_source_ac_short",
            "resistance_ohm": 0.0,
        })

    def shortest_coupling_path(start_node: str, end_node: str) -> list[dict[str, Any]] | None:
        start_key, end_key = start_node.casefold(), end_node.casefold()
        pending = [start_key]
        previous: dict[str, tuple[str, dict[str, Any]] | None] = {start_key: None}
        for node in pending:
            if node == end_key:
                break
            for edge in coupling_adjacency.get(node, []):
                neighbor = edge["node"].casefold()
                if neighbor not in previous:
                    previous[neighbor] = (node, edge)
                    pending.append(neighbor)
        if end_key not in previous:
            return None
        path = []
        node = end_key
        while previous[node] is not None:
            parent, edge = previous[node]
            path.append({
                "reference": edge["reference"],
                "kind": edge["kind"],
                "resistance_ohm": edge["resistance_ohm"],
            })
            node = parent
        path.reverse()
        return path

    loop_nodes = [
        {"loop_id": item["loop_id"], "summing_node": item["summing_node"]}
        for item in loops
    ]
    pairwise_paths = {}
    for left_index, left in enumerate(loop_nodes):
        for right in loop_nodes[left_index + 1:]:
            pair_key = f"{left['loop_id']}->{right['loop_id']}"
            pairwise_paths[pair_key] = shortest_coupling_path(
                left["summing_node"], right["summing_node"]
            )
    unreachable_pairs = [
        pair for pair, path in pairwise_paths.items() if path is None
    ]
    passive_coupling_graph = {
        "schema": "n2s.vendor-tia-passive-coupling-graph/v1",
        "analysis_basis": (
            "Geometry-derived matrix, bus/via and finite input-driver resistors; "
            "independent V_IN sources are nulled to AC shorts; feedback branches, "
            "output loads and op-amp internal models are excluded."
        ),
        "feedback_loop_ids": [item["loop_id"] for item in loop_nodes],
        "feedback_summing_nodes": loop_nodes,
        "coupling_resistor_count": coupling_resistor_count,
        "edge_count": len(coupling_edges),
        "edges": coupling_edges,
        "nulled_input_voltage_sources": nulled_input_sources,
        "ideal_input_voltage_links": ideal_input_links,
        "pairwise_path_count": len(pairwise_paths),
        "unreachable_feedback_loop_pairs": unreachable_pairs,
        "all_feedback_summing_nodes_passively_coupled": not unreachable_pairs,
        "pairwise_shortest_paths": pairwise_paths,
        "interpretation": (
            "A path proves passive interconnect connectivity in this reduced graph only; "
            "it does not quantify transfer magnitude, loop independence, return ratio, "
            "or closed-loop stability."
        ),
    }

    driver_refs = [tokens[0] for tokens in devices.values() if tokens[0].upper().startswith("R_DRV_")]
    bus_refs = [tokens[0] for tokens in devices.values() if tokens[0].upper().startswith("RBUS_")]
    return {
        "schema": "n2s.vendor-tia-feedback-topology-audit/v2",
        "matrix_shape": [rows, columns],
        "loop_count": len(loops),
        "loops": loops,
        "model": {
            "file": model_file,
            "subcircuit_name": subcircuit_name,
            "declared_pin_order": model_pins,
            "pin_role_mapping": expected_pin_map,
        },
        "passive_coupling_graph": passive_coupling_graph,
        "coupling_context": {
            "matrix_resistor_count": deck_report.get("matrix_resistor_count"),
            "bus_trace_resistor_count": deck_report.get("bus_trace_resistor_count"),
            "via_barrel_resistor_count": deck_report.get("via_barrel_resistor_count"),
            "input_driver_resistor_count": deck_report.get("input_driver_resistor_count"),
            "input_driver_elements_found": len(driver_refs),
            "bus_resistor_elements_found": len(bus_refs),
            "shared_input_bus_present": bool(bus_refs),
            "interpretation": (
                "The matrix and shared input bus connect TIA summing nodes through "
                "finite impedances; scalar-loop independence must not be assumed."
            ),
        },
        "loop_breakpoint_status": "not_instrumented",
        "return_ratio_matrix_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
        "stability_conclusion": "not_provided",
        "multiport_experiment_manifest": {
            "schema": "n2s.vendor-tia-feedback-experiment-manifest/v1",
            "dimension": len(loops),
            "loop_order": [item["loop_id"] for item in loops],
            "ports": [
                {
                    "port_index": index,
                    "loop_id": item["loop_id"],
                    "positive_terminal": item["candidate_break_port"]["terminal_positive"],
                    "negative_terminal": item["candidate_break_port"]["terminal_negative"],
                    "physical_branch_elements": [
                        {
                            "reference": branch["reference"],
                            "kind": branch["kind"],
                            "node_a": branch["node_a"],
                            "node_b": branch["node_b"],
                        }
                        for branch in item["candidate_break_port"]["branches"]
                    ],
                    "dc_restoration_required": True,
                    "non_injected_loops_must_remain_terminated": True,
                    "injection_source_pair": "not_designed",
                    "source_polarity": "not_validated",
                    "probe_mapping": "not_validated",
                    "return_ratio_column": "not_extracted",
                }
                for index, item in enumerate(loops)
            ],
            "sequential_neutralization_order": [
                {
                    "step": index,
                    "measured_loop": item["loop_id"],
                    "previously_neutralized_loops": [
                        prior["loop_id"] for prior in loops[:index]
                    ],
                    "remaining_loops_terminated": [
                        later["loop_id"] for later in loops[index + 1:]
                    ],
                    "deck_topology_verified": False,
                }
                for index, item in enumerate(loops)
            ],
            "required_validation_gates": [
                "matched_dc_operating_point_for_every_excitation",
                "verified_source_current_sign_and_probe_orientation",
                "all_non_injected_feedback_ports_properly_terminated",
                "sequential_neutralization_topology_verified",
                "all_loops_nulled_base_stability_verified",
                "coupled_stable_and_unstable_reference_matrix_recovered",
            ],
            "status": "planning_only",
            "return_ratio_matrix_extracted": False,
            "interpretation": (
                "Ordered topology manifest only. It does not modify the SPICE deck, "
                "select injection values, prove neutralization, or provide loop "
                "return ratios or a stability conclusion."
            ),
        },
        "next_required_step": (
            "Design and validate per-port paired voltage/current injection and "
            "probe equations against coupled stable and unstable circuits before "
            "instrumenting the vendor TIA deck."
        ),
    }



def compare_vendor_tia_operating_points(
    reference_operating_points: dict[str, float],
    candidate_operating_points: dict[str, float],
    *,
    absolute_tolerance_v: float = 1e-9,
    relative_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Compare matched DC operating-point node voltages from two ngspice runs.

    The comparison is intentionally independent of deck generation and
    simulation execution: callers must supply parsed values from both runs.
    Every reference node must be present in the candidate map and vice versa.
    A node passes when its absolute difference is no larger than the maximum
    of the absolute tolerance and relative tolerance times the reference
    magnitude. This is a numerical comparison, not proof of physical-model
    validity or loop stability.
    """
    if not isinstance(reference_operating_points, dict) or not isinstance(candidate_operating_points, dict):
        raise TypeError("Operating-point inputs must be mappings of node names to voltages.")
    for name, value in (
        ("absolute_tolerance_v", absolute_tolerance_v),
        ("relative_tolerance", relative_tolerance),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and non-negative.")
    if not reference_operating_points:
        raise ValueError("Operating-point comparison requires at least one node.")

    def normalize(values: dict[str, float], label: str) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for node, voltage in values.items():
            if not isinstance(node, str) or not node.strip():
                raise ValueError(f"{label} contains an invalid node name.")
            key = node.strip().casefold()
            if key in normalized:
                raise ValueError(f"{label} contains duplicate node names ignoring case.")
            if isinstance(voltage, bool) or not isinstance(voltage, (int, float)) or not math.isfinite(float(voltage)):
                raise ValueError(f"{label} voltage for node {node!r} must be finite.")
            normalized[key] = float(voltage)
        return normalized

    reference = normalize(reference_operating_points, "reference_operating_points")
    candidate = normalize(candidate_operating_points, "candidate_operating_points")
    missing = sorted(set(reference) - set(candidate))
    unexpected = sorted(set(candidate) - set(reference))
    if missing or unexpected:
        raise ValueError(
            f"Operating-point node inventories differ (missing={missing}, unexpected={unexpected})."
        )

    rows = []
    for node in sorted(reference):
        reference_v = reference[node]
        candidate_v = candidate[node]
        absolute_error = abs(candidate_v - reference_v)
        allowed_error = max(
            float(absolute_tolerance_v),
            float(relative_tolerance) * abs(reference_v),
        )
        rows.append({
            "node": node,
            "reference_voltage_v": reference_v,
            "candidate_voltage_v": candidate_v,
            "absolute_error_v": absolute_error,
            "allowed_error_v": allowed_error,
            "relative_error": (
                absolute_error / abs(reference_v) if reference_v != 0 else (0.0 if absolute_error == 0 else None)
            ),
            "passed": absolute_error <= allowed_error,
        })
    failed = [row["node"] for row in rows if not row["passed"]]
    return {
        "schema": "n2s.vendor-tia-operating-point-comparison/v1",
        "node_count": len(rows),
        "absolute_tolerance_v": float(absolute_tolerance_v),
        "relative_tolerance": float(relative_tolerance),
        "nodes": rows,
        "maximum_absolute_error_v": max(row["absolute_error_v"] for row in rows),
        "passed": not failed,
        "failed_nodes": failed,
        "simulation_performed": False,
        "operating_point_match_verified": not failed,
        "interpretation": (
            "Parsed reference/candidate DC node voltages satisfy the declared numerical tolerances."
            if not failed else
            "One or more parsed DC node voltages exceed the declared tolerances."
        ),
        "limitations": [
            "The caller is responsible for running both decks under identical model, input, temperature and supply conditions.",
            "Only the supplied node-voltage inventory is compared; unlisted node voltages and device branch currents are not covered.",
            "A passing numerical comparison does not validate the amplifier macromodel, other-loop terminations, return ratio or closed-loop stability.",
        ],
    }



def compare_vendor_tia_operating_point_currents(
    reference_branch_currents_a: dict[str, float],
    candidate_branch_currents_a: dict[str, float],
    *,
    absolute_tolerance_a: float = 1e-12,
    relative_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Compare matched DC branch currents supplied by two ngspice runs.

    The mappings must use the same explicit device/branch identifiers and
    current orientation. This helper does not parse simulator output or infer
    polarity from topology; callers must establish those conventions.
    """
    for name, value in (
        ("absolute_tolerance_a", absolute_tolerance_a),
        ("relative_tolerance", relative_tolerance),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and non-negative.")
    if not isinstance(reference_branch_currents_a, dict) or not isinstance(candidate_branch_currents_a, dict):
        raise TypeError("Branch-current inputs must be mappings of branch names to currents.")
    if not reference_branch_currents_a:
        raise ValueError("Branch-current comparison requires at least one branch.")

    def normalize(values: dict[str, float], label: str) -> dict[str, float]:
        result: dict[str, float] = {}
        for name, current in values.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{label} contains an invalid branch name.")
            key = name.strip().casefold()
            if key in result:
                raise ValueError(f"{label} contains duplicate branch names ignoring case.")
            if isinstance(current, bool) or not isinstance(current, (int, float)) or not math.isfinite(float(current)):
                raise ValueError(f"{label} current for branch {name!r} must be finite.")
            result[key] = float(current)
        return result

    reference = normalize(reference_branch_currents_a, "reference_branch_currents_a")
    candidate = normalize(candidate_branch_currents_a, "candidate_branch_currents_a")
    missing = sorted(set(reference) - set(candidate))
    unexpected = sorted(set(candidate) - set(reference))
    if missing or unexpected:
        raise ValueError(
            f"Branch-current inventories differ (missing={missing}, unexpected={unexpected})."
        )

    rows = []
    for branch in sorted(reference):
        ref = reference[branch]
        got = candidate[branch]
        error = abs(got - ref)
        allowed = max(float(absolute_tolerance_a), float(relative_tolerance) * abs(ref))
        rows.append({
            "branch": branch,
            "reference_current_a": ref,
            "candidate_current_a": got,
            "absolute_error_a": error,
            "allowed_error_a": allowed,
            "relative_error": error / abs(ref) if ref != 0 else (0.0 if error == 0 else None),
            "passed": error <= allowed,
        })
    failed = [row["branch"] for row in rows if not row["passed"]]
    return {
        "schema": "n2s.vendor-tia-operating-point-current-comparison/v1",
        "branch_count": len(rows),
        "absolute_tolerance_a": float(absolute_tolerance_a),
        "relative_tolerance": float(relative_tolerance),
        "branches": rows,
        "maximum_absolute_error_a": max(row["absolute_error_a"] for row in rows),
        "passed": not failed,
        "failed_branches": failed,
        "interpretation": (
            "Parsed reference/candidate DC branch currents satisfy the declared numerical tolerances."
            if not failed else
            "One or more parsed DC branch currents exceed the declared tolerances."
        ),
        "limitations": [
            "The caller must use identical branch-current orientation and device reference naming in both runs.",
            "This helper compares supplied data only; it does not execute ngspice or extract branch currents.",
            "A passing branch-current comparison does not establish loop stability or macromodel validity.",
        ],
    }


def parse_ngspice_operating_point_branch_currents(
    console_output: str,
    device_references: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Parse explicitly printed top-level device currents from ngspice output.

    For resistor devices, ngspice's @rname[i] vector is positive from the
    first listed node to the second. Voltage-source i(Vname) follows ngspice's
    voltage-source reference direction. The caller must retain identical
    device references and terminal order between compared decks.
    """
    if not isinstance(console_output, str) or not console_output.strip():
        raise ValueError("console_output must be non-empty ngspice text.")
    if not isinstance(device_references, (list, tuple)) or not device_references:
        raise ValueError("device_references must contain at least one device.")
    names: list[str] = []
    seen: set[str] = set()
    for reference in device_references:
        if not isinstance(reference, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", reference):
            raise ValueError("Every device reference must be a simple SPICE identifier.")
        if reference.casefold() in seen:
            raise ValueError("Device references must be unique ignoring case.")
        seen.add(reference.casefold())
        names.append(reference)

    currents: dict[str, float] = {}
    for reference in names:
        patterns = (
            rf"(?im)^\s*i\(\s*{re.escape(reference)}\s*\)\s*=\s*"
            rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            rf"(?im)^\s*@{re.escape(reference)}\[i\]\s*=\s*"
            rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
        )
        match = next((m for pattern in patterns if (m := re.search(pattern, console_output))), None)
        if not match:
            raise ValueError(f"ngspice output did not contain a supported current vector for {reference}.")
        value = float(match.group(1))
        if not math.isfinite(value):
            raise ValueError(f"ngspice returned non-finite current for {reference}.")
        currents[reference] = value
    return currents



def _extract_top_level_resistor_terminals(deck_text: str, label: str) -> dict[str, tuple[str, str]]:
    """Extract simple top-level resistor terminal order from SPICE device lines."""
    if not isinstance(deck_text, str) or not deck_text.strip():
        raise ValueError(f"{label} deck must be non-empty.")
    inventory: dict[str, tuple[str, str]] = {}
    in_control = False
    for line_number, raw in enumerate(deck_text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("*"):
            continue
        folded = stripped.casefold()
        if folded == ".control":
            in_control = True
            continue
        if folded == ".endc":
            in_control = False
            continue
        if in_control or stripped.startswith("."):
            continue
        if stripped.startswith("+"):
            raise ValueError(f"{label} deck continuation syntax is unsupported for resistor-current topology checks.")
        tokens = stripped.split()
        reference = tokens[0]
        if not reference.casefold().startswith("r"):
            continue
        if len(tokens) != 4:
            raise ValueError(
                f"{label} resistor line {line_number} must use 'Rname node1 node2 value' syntax."
            )
        key = reference.casefold()
        if key in inventory:
            raise ValueError(f"{label} deck contains duplicate resistor reference {reference}.")
        inventory[key] = (tokens[1].casefold(), tokens[2].casefold())
    return inventory


def run_vendor_tia_operating_point_comparison(
    reference_deck_text: str,
    candidate_deck_text: str,
    node_names: list[str] | tuple[str, ...],
    output_dir: str | Path,
    *,
    absolute_tolerance_v: float = 1e-9,
    relative_tolerance: float = 1e-6,
    resistor_current_references: list[str] | tuple[str, ...] = (),
    voltage_source_current_references: list[str] | tuple[str, ...] = (),
    absolute_current_tolerance_a: float = 1e-12,
    relative_current_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Run paired ngspice operating points and compare explicit voltage/current probes.

    Resistor probes use @Rname[i] and must be top-level resistors present in both
    decks with identical terminal order. Voltage-source probes use i(Vname);
    a source may be candidate-only when it is introduced by the transformation.
    Only shared voltage-source probes are compared between runs.
    """

    import subprocess
    import shutil
    from pathlib import Path

    if not isinstance(reference_deck_text, str) or not reference_deck_text.strip():
        raise ValueError("reference_deck_text must be a non-empty SPICE deck.")
    if not isinstance(candidate_deck_text, str) or not candidate_deck_text.strip():
        raise ValueError("candidate_deck_text must be a non-empty SPICE deck.")
    if not isinstance(node_names, (list, tuple)) or not node_names:
        raise ValueError("node_names must contain at least one node.")
    normalized_nodes: list[str] = []
    seen_nodes: set[str] = set()
    for node in node_names:
        if not isinstance(node, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node):
            raise ValueError("Every probe node must be a simple SPICE node identifier.")
        if node.casefold() in seen_nodes:
            raise ValueError("Probe node names must be unique ignoring case.")
        seen_nodes.add(node.casefold())
        normalized_nodes.append(node)
    if not isinstance(resistor_current_references, (list, tuple)):
        raise TypeError("resistor_current_references must be a list or tuple.")
    normalized_resistors: list[str] = []
    seen_resistors: set[str] = set()
    for reference in resistor_current_references:
        if not isinstance(reference, str) or not re.fullmatch(r"R[A-Za-z0-9_]*", reference, re.IGNORECASE):
            raise ValueError("Current probes must identify simple resistor references.")
        if reference.casefold() in seen_resistors:
            raise ValueError("Resistor current references must be unique ignoring case.")
        seen_resistors.add(reference.casefold())
        normalized_resistors.append(reference)
    if not isinstance(voltage_source_current_references, (list, tuple)):
        raise TypeError("voltage_source_current_references must be a list or tuple.")
    normalized_voltage_sources: list[str] = []
    seen_voltage_sources: set[str] = set()
    for reference in voltage_source_current_references:
        if not isinstance(reference, str) or not re.fullmatch(r"V[A-Za-z0-9_]*", reference, re.IGNORECASE):
            raise ValueError("Current probes must identify simple voltage-source references.")
        if reference.casefold() in seen_voltage_sources:
            raise ValueError("Voltage-source current references must be unique ignoring case.")
        seen_voltage_sources.add(reference.casefold())
        normalized_voltage_sources.append(reference)
    for name, value in (
        ("absolute_current_tolerance_a", absolute_current_tolerance_a),
        ("relative_current_tolerance", relative_current_tolerance),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    # Voltage-source probes may intentionally exist only in the candidate deck
    # (for example, a zero-volt source inserted into a series-injection branch).
    # The source current is then reported as a candidate measurement, not treated
    # as a paired reference current.
    reference_device_lines = {
        line.strip().split()[0].casefold()
        for line in reference_deck_text.splitlines()
        if line.strip() and not line.strip().startswith(("*", "."))
        and not line.strip().startswith("+")
    }
    candidate_device_lines = {
        line.strip().split()[0].casefold()
        for line in candidate_deck_text.splitlines()
        if line.strip() and not line.strip().startswith(("*", "."))
        and not line.strip().startswith("+")
    }
    missing_reference_sources = [
        name for name in normalized_voltage_sources
        if name.casefold() not in reference_device_lines
    ]
    missing_candidate_sources = [
        name for name in normalized_voltage_sources
        if name.casefold() not in candidate_device_lines
    ]
    if missing_candidate_sources:
        raise ValueError(
            f"candidate deck does not declare voltage source(s) {missing_candidate_sources}."
        )
    paired_voltage_sources = [
        name for name in normalized_voltage_sources
        if name.casefold() in reference_device_lines
    ]
    candidate_only_voltage_sources = [
        name for name in normalized_voltage_sources
        if name.casefold() not in reference_device_lines
    ]
    if normalized_resistors:
        reference_terminals = _extract_top_level_resistor_terminals(
            reference_deck_text, "reference"
        )
        candidate_terminals = _extract_top_level_resistor_terminals(
            candidate_deck_text, "candidate"
        )
        for reference in normalized_resistors:
            key = reference.casefold()
            if key not in reference_terminals:
                raise ValueError(f"reference deck does not declare top-level resistor {reference}.")
            if key not in candidate_terminals:
                raise ValueError(f"candidate deck does not declare top-level resistor {reference}.")
            if reference_terminals[key] != candidate_terminals[key]:
                raise ValueError(
                    f"Resistor {reference} terminal order differs between reference "
                    f"and candidate decks: {reference_terminals[key]} != {candidate_terminals[key]}."
                )

    executable = shutil.which("ngspice")
    if executable is None:
        raise RuntimeError("ngspice is required for paired operating-point comparison.")

    def prepare(text: str, label: str, destination: Path) -> Path:
        lines = text.splitlines()
        include_lines = [
            line.strip() for line in lines
            if line.strip().casefold().startswith(".include ")
        ]
        if len(include_lines) != 1 or len(include_lines[0].split(maxsplit=1)) != 2:
            raise ValueError(f"{label} deck must contain exactly one simple .include directive.")
        include_match = re.fullmatch(r'(?i)\.include\s+"?([^"]+?)"?', include_lines[0])
        if not include_match:
            raise ValueError(f"{label} deck has an unsupported .include path.")
        model_path = Path(include_match.group(1)).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"{label} model file does not exist: {model_path}")
        output: list[str] = []
        in_control = False
        control_count = endc_count = 0
        for line_number, raw in enumerate(lines, start=1):
            stripped = raw.strip()
            folded = stripped.casefold()
            if folded == ".control":
                control_count += 1
                if control_count != 1 or in_control:
                    raise ValueError(f"{label} deck has nested or duplicate .control at line {line_number}.")
                in_control = True
                output.append(".control")
                output.append("set noaskquit")
                output.append("op")
                for node in normalized_nodes:
                    output.append(f"print v({node})")
                for reference in normalized_resistors:
                    output.append(f"let n2s_current_{reference.casefold()} = @{reference.casefold()}[i]")
                    output.append(f"print n2s_current_{reference.casefold()}")
                for reference in normalized_voltage_sources:
                    if reference.casefold() in {
                        name.casefold() for name in (
                            normalized_voltage_sources
                            if label == "candidate" else paired_voltage_sources
                        )
                    }:
                        output.append(f"let n2s_current_{reference.casefold()} = i({reference.casefold()})")
                        output.append(f"print n2s_current_{reference.casefold()}")
                output.extend(["quit", ".endc"])
                continue
            if folded == ".endc":
                endc_count += 1
                if not in_control or endc_count != 1:
                    raise ValueError(f"{label} deck has unmatched .endc at line {line_number}.")
                in_control = False
                continue
            if in_control:
                continue
            if stripped.startswith("+"):
                raise ValueError(f"{label} deck continuation syntax is unsupported.")
            output.append(raw)
        if control_count != 1 or endc_count != 1 or in_control:
            raise ValueError(f"{label} deck must have exactly one balanced .control block.")
        # Resolve the model include before changing cwd for isolated execution.
        for index, raw in enumerate(output):
            if raw.strip().casefold().startswith(".include "):
                output[index] = f'.include "{model_path.as_posix()}"'
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / f"{label}.cir"
        path.write_text("\n".join(output) + "\n", encoding="utf-8")
        return path

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    reference_path = prepare(reference_deck_text, "reference", root / "reference")
    candidate_path = prepare(candidate_deck_text, "candidate", root / "candidate")

    def execute(path: Path, label: str) -> tuple[dict[str, float], dict[str, float], str]:
        completed = subprocess.run(
            [executable, "-b", str(path)],
            cwd=path.parent,
            capture_output=True,
            text=True,
            check=False,
        )
        console = completed.stdout + "\n" + completed.stderr
        (path.parent / "ngspice.log").write_text(console, encoding="utf-8")
        if completed.returncode != 0 or "No. of Data Rows" not in console:
            raise RuntimeError(
                f"{label} ngspice operating-point run failed (exit={completed.returncode}). "
                f"See {path.parent / 'ngspice.log'}."
            )
        values: dict[str, float] = {}
        for node in normalized_nodes:
            match = re.search(
                rf"(?im)^\s*v\(\s*{re.escape(node)}\s*\)\s*=\s*"
                rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                console,
            )
            if not match:
                raise ValueError(f"{label} ngspice output did not contain v({node}).")
            value = float(match.group(1))
            if not math.isfinite(value):
                raise ValueError(f"{label} ngspice returned non-finite v({node}).")
            values[node] = value
        currents: dict[str, float] = {}
        source_probes = (
            normalized_voltage_sources
            if label == "candidate" else paired_voltage_sources
        )
        for reference in [*normalized_resistors, *source_probes]:
            vector_name = f"n2s_current_{reference.casefold()}"
            current_match = re.search(
                rf"(?im)^\s*{re.escape(vector_name)}\s*=\s*"
                rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                console,
            )
            if not current_match:
                raise ValueError(f"{label} ngspice output did not contain resistor current {reference}.")
            current = float(current_match.group(1))
            if not math.isfinite(current):
                raise ValueError(f"{label} ngspice returned non-finite current for {reference}.")
            currents[reference] = current
        return values, currents, console

    reference_values, reference_currents, _ = execute(reference_path, "reference")
    candidate_values, candidate_currents, _ = execute(candidate_path, "candidate")
    comparison = compare_vendor_tia_operating_points(
        reference_values,
        candidate_values,
        absolute_tolerance_v=absolute_tolerance_v,
        relative_tolerance=relative_tolerance,
    )
    current_comparison = None
    if normalized_resistors:
        current_comparison = compare_vendor_tia_operating_point_currents(
            {name: reference_currents[name] for name in normalized_resistors},
            {name: candidate_currents[name] for name in normalized_resistors},
            absolute_tolerance_a=absolute_current_tolerance_a,
            relative_tolerance=relative_current_tolerance,
        )
    voltage_source_current_comparison = None
    if paired_voltage_sources:
        voltage_source_current_comparison = compare_vendor_tia_operating_point_currents(
            {name: reference_currents[name] for name in paired_voltage_sources},
            {name: candidate_currents[name] for name in paired_voltage_sources},
            absolute_tolerance_a=absolute_current_tolerance_a,
            relative_tolerance=relative_current_tolerance,
        )
    all_passed = (
        comparison["passed"]
        and (current_comparison is None or current_comparison["passed"])
        and (
            voltage_source_current_comparison is None
            or voltage_source_current_comparison["passed"]
        )
    )
    return {
        "schema": "n2s.vendor-tia-operating-point-simulation-comparison/v2",
        "engine": "ngspice",
        "simulation_performed": True,
        "reference_deck": str(reference_path),
        "candidate_deck": str(candidate_path),
        "reference_operating_points_v": reference_values,
        "candidate_operating_points_v": candidate_values,
        "comparison": comparison,
        "reference_resistor_currents_a": reference_currents,
        "candidate_resistor_currents_a": candidate_currents,
        "current_comparison": current_comparison,
        "voltage_source_current_comparison": voltage_source_current_comparison,
        "reference_voltage_source_currents_a": {
            name: reference_currents[name] for name in paired_voltage_sources
        },
        "candidate_voltage_source_currents_a": {
            name: candidate_currents[name] for name in normalized_voltage_sources
        },
        "candidate_only_voltage_source_currents_a": {
            name: candidate_currents[name] for name in candidate_only_voltage_sources
        },
        "candidate_only_voltage_source_probes": candidate_only_voltage_sources,
        "operating_point_match_verified": all_passed,
        "limitations": [
            "Only explicitly listed node voltages and (when requested) named top-level resistor and voltage-source currents are compared.",
            "Resistor current probes use ngspice @device[i], positive from the resistor's first listed node to its second.",
            "Voltage-source current probes use ngspice i(Vname) and are positive into the source's positive terminal.",
            "Candidate-only voltage-source currents are observations of the transformed circuit and have no reference-current comparison.",
            "Resistor terminal order must remain identical in both decks; subcircuit-internal currents are not covered.",
            "The supplied model and deck parameters must be identical except for the intended injection transformation.",
            "A DC operating-point match does not validate AC loop gain, other-loop termination, or stability.",
        ],
    }


def generate_vendor_tia_series_voltage_injection_deck(
    deck_text: str,
    deck_report: dict[str, Any],
    loop_id: str,
    *,
    ac_injection_voltage_v: float = 1.0,
) -> tuple[str, dict[str, Any]]:
    """Insert an AC voltage source in series with one complete feedback branch.

    The audited parallel R/C feedback elements are moved together to an
    internal node. An ideal source with DC=0 is inserted between the original
    positive terminal and that node. Its zero-volt DC operating point preserves
    the original feedback connectivity; its AC value provides series injection.
    This is a topology-preserving candidate, not a return-ratio extractor.
    """
    if not isinstance(loop_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", loop_id):
        raise ValueError("loop_id must be a simple audited loop identifier.")
    if (
        isinstance(ac_injection_voltage_v, bool)
        or not isinstance(ac_injection_voltage_v, (int, float))
        or not math.isfinite(float(ac_injection_voltage_v))
        or ac_injection_voltage_v <= 0
    ):
        raise ValueError("ac_injection_voltage_v must be a finite positive number.")

    audit = audit_vendor_tia_feedback_topology(deck_text, deck_report)
    matches = [item for item in audit["loops"] if item["loop_id"].casefold() == loop_id.casefold()]
    if len(matches) != 1:
        raise ValueError(f"loop_id {loop_id!r} does not identify exactly one audited feedback port.")
    port = matches[0]["candidate_break_port"]
    positive = port["terminal_positive"]
    negative = port["terminal_negative"]
    branch_refs = {item["reference"].casefold() for item in port["branches"]}
    source_ref = f"V_TIA_SERIES_INJ_{loop_id}"
    internal_node = f"N_TIA_SERIES_INJ_{loop_id}"

    # Insert zero-volt sense sources in every feedback branch. ngspice
    # exposes i(Vsource) consistently for AC wrdata; arbitrary resistor/capacitor
    # @device[i] expressions are deliberately avoided. The sense sources have
    # zero DC drop, so the original feedback network remains DC-equivalent.
    feedback_current_terms: list[str] = []
    sense_sources: list[dict[str, str]] = []
    for index, branch in enumerate(port["branches"]):
        reference = branch["reference"]
        node_a = branch["node_a"]
        node_b = branch["node_b"]
        if node_a.casefold() == positive.casefold():
            oriented_positive, oriented_negative = internal_node, negative
            current_sign = "+"
        elif node_b.casefold() == positive.casefold():
            oriented_positive, oriented_negative = negative, internal_node
            current_sign = "-"
        else:
            raise ValueError(
                f"Feedback branch {reference!r} does not identify the positive port terminal."
            )
        sense_ref = f"V_TIA_FB_SENSE_{loop_id}_{index}"
        sense_node = f"N_TIA_FB_SENSE_{loop_id}_{index}"
        sense_sources.append({
            "reference": sense_ref,
            "node_a": oriented_positive,
            "node_b": sense_node,
            "branch_node": oriented_negative,
            "sense_node": sense_node,
            "current_sign": current_sign,
            "feedback_reference": reference,
        })
        feedback_current_terms.append(
            f"i({sense_ref})" if current_sign == "+" else f"-i({sense_ref})"
        )
    feedback_current_expression = " + ".join(feedback_current_terms)

    if not feedback_current_expression:
        raise ValueError("Audited feedback port has no current terms for KCL validation.")

    occupied_refs: set[str] = set()
    occupied_nodes: set[str] = set()
    control_count = endc_count = ac_count = 0
    in_control = False
    moved: set[str] = set()
    output: list[str] = []
    for line_number, raw_line in enumerate(deck_text.splitlines(), start=1):
        stripped = raw_line.strip()
        folded = stripped.casefold()
        if folded == ".control":
            control_count += 1
            if control_count != 1 or in_control:
                raise ValueError("Series-injection deck requires exactly one balanced .control block.")
            in_control = True
            output.append(raw_line)
            continue
        if folded == ".endc":
            endc_count += 1
            if not in_control or endc_count != 1:
                raise ValueError("SPICE .endc without .control in source deck.")
            in_control = False
            output.append(raw_line)
            continue
        if not in_control and stripped and not stripped.startswith("*"):
            if stripped.startswith("+"):
                raise ValueError("SPICE continuation syntax is unsupported for series-injection topology edits.")
            tokens = stripped.split()
            reference = tokens[0].casefold()
            if reference.startswith("."):
                if reference not in {".include", ".option", ".temp", ".title", ".end", ".save", ".probe"}:
                    raise ValueError(f"Unsupported SPICE directive {tokens[0]!r} in series-injection deck.")
                output.append(raw_line)
                continue
            if reference in occupied_refs:
                raise ValueError(f"Duplicate device reference {tokens[0]!r} in source deck.")
            occupied_refs.add(reference)
            if len(tokens) >= 3:
                occupied_nodes.update(token.casefold() for token in tokens[1:-1])
            if reference in branch_refs:
                if len(tokens) != 4 or reference[0] not in {"r", "c"}:
                    raise ValueError(f"Audited feedback element {tokens[0]!r} must be a two-terminal R/C element.")
                endpoints = [tokens[1].casefold(), tokens[2].casefold()]
                if endpoints.count(positive.casefold()) != 1 or endpoints.count(negative.casefold()) != 1:
                    raise ValueError(f"Feedback element {tokens[0]!r} no longer spans the audited port.")
                positive_index = 1 if endpoints[0] == positive.casefold() else 2
                negative_index = 2 if positive_index == 1 else 1
                branch_index = next(
                    index for index, item in enumerate(port["branches"])
                    if item["reference"].casefold() == reference
                )
                sense = sense_sources[branch_index]
                tokens[positive_index] = sense["sense_node"]
                output.append(" ".join(tokens))
                # Sense source is oriented from the relocated positive side
                # toward the original negative side. For reversed original
                # elements the source's nodes follow the element orientation.
                if sense["current_sign"] == "+":
                    output.append(
                        f"{sense['reference']} {internal_node} {sense['sense_node']} DC 0"
                    )
                else:
                    output.append(
                        f"{sense['reference']} {negative} {sense['sense_node']} DC 0"
                    )
                moved.add(reference)
                continue
            output.append(raw_line)
            continue
        if in_control and re.fullmatch(r"ac\s+dec\s+100\s+1\s+100meg", folded):
            ac_count += 1
            output.extend([
                "set wr_singlescale",
                raw_line,
                f"let tia_series_injection_voltage = v({positive}) - v({internal_node})",
                f"let tia_series_injection_current = i({source_ref})",
                f"let tia_series_feedback_current = {feedback_current_expression}",
                f'wrdata vendor_tia_series_injection_{loop_id}_ac.dat tia_series_injection_voltage tia_series_injection_current tia_series_feedback_current',
            ])
            continue
        output.append(raw_line)

    if control_count != 1 or endc_count != 1 or in_control:
        raise ValueError("Source deck must contain exactly one balanced .control/.endc block.")
    if ac_count != 1:
        raise ValueError("Source deck must contain one supported AC analysis command.")
    if moved != branch_refs:
        raise ValueError(f"Could not relocate every audited parallel feedback element: {sorted(branch_refs - moved)}.")

    if source_ref.casefold() in occupied_refs:
        raise ValueError("Generated series-injection source reference collides with an existing device.")
    if source_ref.casefold() in occupied_nodes:
        raise ValueError("Generated series-injection source reference collides with an existing SPICE node.")
    if internal_node.casefold() in occupied_nodes:
        raise ValueError("Generated series-injection node collides with an existing SPICE node.")
    for sense in sense_sources:
        if sense["reference"].casefold() in occupied_refs or sense["reference"].casefold() in occupied_nodes:
            raise ValueError(f"Generated feedback sense source {sense['reference']} collides with the source deck.")
        if sense["sense_node"].casefold() in occupied_nodes:
            raise ValueError(f"Generated feedback sense node {sense['sense_node']} collides with the source deck.")
    control_index = next((i for i, line in enumerate(output) if line.strip().casefold() == ".control"), None)
    if control_index is None:
        raise ValueError("Source deck .control insertion point is missing.")
    output.insert(control_index, f"{source_ref} {positive} {internal_node} DC 0 AC {float(ac_injection_voltage_v):.12g}")
    generated = "\n".join(output)
    if not generated.endswith("\n"):
        generated += "\n"
    return generated, {
        "schema": "n2s.vendor-tia-series-voltage-injection-deck/v1",
        "loop_id": loop_id,
        "port_id": port["port_id"],
        "positive_terminal": positive,
        "negative_terminal": negative,
        "injection_node": internal_node,
        "injection_source": {
            "reference": source_ref,
            "positive_node": positive,
            "negative_node": internal_node,
            "dc_voltage_v": 0.0,
            "ac_voltage_v": float(ac_injection_voltage_v),
            "current_sign_convention": f"positive {source_ref} current flows from {positive} to {internal_node}",
        },
        "feedback_current_kcl_expression": feedback_current_expression,
        "feedback_current_kcl_terms": feedback_current_terms,
        "feedback_sense_sources": sense_sources,
        "relocated_feedback_elements": [item["reference"] for item in port["branches"]],
        "all_parallel_feedback_elements_preserved": True,
        "dc_feedback_connectivity_preserved_by_zero_volt_series_source": True,
        "simulation_performed": False,
        "return_ratio_measured": False,
        "operating_point_match_verified": False,
        "other_loop_terminations_verified": False,
        "stability_conclusion": "not_provided",
        "interpretation": (
            "Series-injection topology candidate: every audited parallel feedback "
            "element is retained and moved to the internal node; an ideal zero-DC "
            "source is inserted in series. DC connectivity is structurally preserved, "
            "but operating-point equivalence, probe polarity and return ratio remain unverified."
        ),
    }


def validate_vendor_tia_series_voltage_injection_candidate(
    original_deck_text: str,
    deck_report: dict[str, Any],
    candidate_deck_text: str,
    loop_id: str,
) -> dict[str, Any]:
    """Validate a series-injection candidate against its original audited TIA.

    The selected parallel R/C elements must remain present with only their
    audited positive-side terminal moved to the declared internal node. A
    zero-DC voltage source must connect the original positive terminal to that
    node. All other devices and non-device deck structure must be preserved.

    This is a structural contract check, not a simulated DC operating-point
    comparison, a paired Tian experiment, or a stability qualification.
    """
    if not isinstance(candidate_deck_text, str) or not candidate_deck_text.strip():
        raise ValueError("candidate_deck_text must be a non-empty SPICE deck.")
    audit = audit_vendor_tia_feedback_topology(original_deck_text, deck_report)
    matches = [
        item for item in audit["loops"]
        if item["loop_id"].casefold() == str(loop_id).casefold()
    ]
    if len(matches) != 1:
        raise ValueError(f"loop_id {loop_id!r} does not identify exactly one audited feedback port.")
    selected = matches[0]
    port = selected["candidate_break_port"]
    positive = port["terminal_positive"]
    negative = port["terminal_negative"]
    internal_node = f"N_TIA_SERIES_INJ_{selected['loop_id']}"
    source_ref = f"V_TIA_SERIES_INJ_{selected['loop_id']}".casefold()
    selected_refs = {
        branch["reference"].casefold()
        for branch in port["branches"]
    }
    feedback_current_terms: list[str] = []
    expected_sense_sources: list[tuple[str, str, str, str]] = []
    for index, branch in enumerate(port["branches"]):
        reference = branch["reference"]
        sense_ref = f"V_TIA_FB_SENSE_{selected['loop_id']}_{index}"
        sense_node = f"N_TIA_FB_SENSE_{selected['loop_id']}_{index}"
        if branch["node_a"].casefold() == positive.casefold():
            expected_sense_sources.append((sense_ref, internal_node, sense_node, reference))
            feedback_current_terms.append(f"i({sense_ref})")
        elif branch["node_b"].casefold() == positive.casefold():
            expected_sense_sources.append((sense_ref, negative, sense_node, reference))
            feedback_current_terms.append(f"-i({sense_ref})")
        else:
            raise ValueError(
                f"Feedback branch {reference!r} does not identify the positive port terminal."
            )
    feedback_current_expression = " + ".join(feedback_current_terms)

    if not feedback_current_expression:
        raise ValueError("Audited feedback port has no current terms for KCL validation.")

    def inventory(deck: str, label: str) -> dict[str, list[str]]:
        devices: dict[str, list[str]] = {}
        in_control = False
        for line_number, raw in enumerate(deck.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("*"):
                continue
            folded = line.casefold()
            if folded == ".control":
                if in_control:
                    raise ValueError(f"{label} contains a nested .control block.")
                in_control = True
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"{label} contains an unmatched .endc.")
                in_control = False
                continue
            if in_control or line.startswith("."):
                continue
            if line.startswith("+"):
                raise ValueError(f"{label} contains unsupported continuation syntax.")
            tokens = line.split()
            reference = tokens[0].casefold()
            if reference in devices:
                raise ValueError(f"{label} contains duplicate device reference {tokens[0]}.")
            devices[reference] = tokens
        if in_control:
            raise ValueError(f"{label} has an unterminated .control block.")
        return devices

    def non_device_structure(deck: str, label: str) -> list[str]:
        structure: list[str] = []
        in_control = False
        control_seen = False
        for raw in deck.splitlines():
            line = raw.strip()
            if not line or line.startswith("*"):
                continue
            folded = " ".join(line.split()).casefold()
            if folded == ".control":
                if in_control or control_seen:
                    raise ValueError(f"{label} contains duplicate or nested .control blocks.")
                in_control = control_seen = True
                structure.append(".control")
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"{label} contains an unmatched .endc.")
                in_control = False
                structure.append(".endc")
                continue
            if line.startswith("+"):
                raise ValueError(f"{label} contains unsupported continuation syntax.")
            if in_control or line.startswith("."):
                structure.append(folded)
        if in_control:
            raise ValueError(f"{label} has an unterminated .control block.")
        return structure

    original = inventory(original_deck_text, "original deck")
    candidate = inventory(candidate_deck_text, "candidate deck")
    for sense_ref, source_node, sense_node, feedback_ref in expected_sense_sources:
        source_tokens = candidate.get(sense_ref.casefold())
        if (
            source_tokens is None or len(source_tokens) != 5
            or source_tokens[1].casefold() != source_node.casefold()
            or source_tokens[2].casefold() != sense_node.casefold()
            or source_tokens[3].casefold() != "dc"
            or float(source_tokens[4]) != 0.0
        ):
            raise ValueError(f"Feedback sense source {sense_ref} is missing or malformed.")
    expected_commands = [
        f"let tia_series_injection_voltage = v({positive}) - v({internal_node})".casefold(),
        f"let tia_series_injection_current = i(v_tia_series_inj_{selected['loop_id']})".casefold(),
        "set wr_singlescale",
        (
            f"let tia_series_feedback_current = "
            f"{feedback_current_expression}"
        ).casefold(),
        (
            f"wrdata vendor_tia_series_injection_{selected['loop_id']}_ac.dat "
            "tia_series_injection_voltage tia_series_injection_current tia_series_feedback_current"
        ).casefold(),
    ]
    # Remove the required measurement commands from the candidate control
    # structure before comparing the untouched deck scaffold. Validate counts
    # first, then compare the remaining lines in original order.
    structure = non_device_structure(candidate_deck_text, "candidate deck")
    for command in expected_commands:
        normalized = " ".join(command.split())
        if structure.count(normalized) != 1:
            raise ValueError("Candidate is missing or duplicates a required series-injection measurement command.")
        structure.remove(normalized)
    if structure != non_device_structure(original_deck_text, "original deck"):
        raise ValueError("Candidate non-device structure changed or is missing from the original deck.")

    expected_added_refs = {source_ref, *(item[0].casefold() for item in expected_sense_sources)}
    if set(candidate) - set(original) != expected_added_refs:
        raise ValueError("Candidate must add exactly the series-injection source and audited zero-volt branch sense sources.")
    sense_by_feedback = {
        feedback_ref.casefold(): (sense_ref, source_node, sense_node)
        for sense_ref, source_node, sense_node, feedback_ref in expected_sense_sources
    }
    relocated: list[str] = []
    for reference, tokens in original.items():
        if reference == source_ref:
            raise ValueError("Original deck already contains the generated series-injection source reference.")
        if reference in selected_refs:
            endpoints = [tokens[1].casefold(), tokens[2].casefold()]
            if endpoints.count(positive.casefold()) != 1 or endpoints.count(negative.casefold()) != 1:
                raise ValueError(f"Original feedback element {tokens[0]} no longer spans its audited port.")
            sense_ref, _source_node, sense_node = sense_by_feedback[reference]
            expected = list(tokens)
            positive_index = 1 if endpoints[0] == positive.casefold() else 2
            expected[positive_index] = sense_node
            actual = candidate.get(reference)
            if actual != expected:
                raise ValueError(f"Selected feedback element {tokens[0]} was not relocated to its audited sense node.")
            relocated.append(reference)
        elif candidate.get(reference) != tokens:
            raise ValueError(f"Non-selected device {tokens[0]} changed or is missing from candidate deck.")

    source = candidate[source_ref]
    if (
        len(source) != 7
        or source[0][0:1].casefold() != "v"
        or source[1].casefold() != positive.casefold()
        or source[2].casefold() != internal_node.casefold()
        or source[3].casefold() != "dc"
        or float(source[4]) != 0.0
        or source[5].casefold() != "ac"
    ):
        raise ValueError("Series-injection source terminals or DC/AC declaration differ from the audited contract.")
    try:
        amplitude = float(source[6])
    except ValueError:
        raise ValueError("Series-injection AC amplitude must be a numeric literal.") from None
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError("Series-injection AC amplitude must be positive and finite.")

    return {
        "schema": "n2s.vendor-tia-series-voltage-injection-candidate-validation/v1",
        "valid": True,
        "loop_id": selected["loop_id"],
        "series_source": {
            "reference": source[0],
            "positive_node": source[1],
            "negative_node": source[2],
            "dc_voltage_v": 0.0,
            "ac_voltage_v": amplitude,
            "orientation_matches_audited_port": True,
        },
        "relocated_feedback_elements": sorted(selected_refs),
        "non_selected_feedback_elements_preserved": sum(
            len(loop["candidate_break_port"]["branches"])
            for loop in audit["loops"]
            if loop["loop_id"].casefold() != selected["loop_id"].casefold()
        ),
        "all_other_devices_preserved": True,
        "dc_feedback_connectivity_structurally_preserved": True,
        "structural_validation_only": True,
        "operating_point_equivalence_verified": False,
        "return_ratio_measured": False,
        "stability_conclusion": "not_provided",
        "interpretation": (
            "The series-injection candidate matches the audited structural contract. "
            "The retained feedback elements and zero-DC series source preserve a DC "
            "connection structurally, but electrical bias equivalence, loop isolation, "
            "return ratio and stability remain unverified."
        ),
    }


def validate_vendor_tia_voltage_injection_candidate(
    original_deck_text: str,
    deck_report: dict[str, Any],
    candidate_deck_text: str,
    loop_id: str,
) -> dict[str, Any]:
    """Validate a generated single-port cut candidate against its original audited TIA.

    Checks the selected feedback branch is completely removed, all non-selected
    feedback branches remain byte-for-byte equivalent as device records, and
    the declared DC-restoration resistor/source span the audited ordered port.
    This is structural validation only; it does not verify remaining-loop
    termination adequacy, bias equivalence, loop gain or stability.
    """
    if not isinstance(candidate_deck_text, str) or not candidate_deck_text.strip():
        raise ValueError("candidate_deck_text must be a non-empty SPICE deck.")
    audit = audit_vendor_tia_feedback_topology(original_deck_text, deck_report)
    matches = [item for item in audit["loops"] if item["loop_id"].casefold() == str(loop_id).casefold()]
    if len(matches) != 1:
        raise ValueError(f"loop_id {loop_id!r} does not identify exactly one audited feedback port.")
    selected = matches[0]
    selected_refs = {branch["reference"].casefold() for branch in selected["candidate_break_port"]["branches"]}

    def inventory(deck: str, label: str) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        in_control = False
        for line_number, raw in enumerate(deck.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("*"):
                continue
            folded = line.casefold()
            if folded == ".control":
                if in_control:
                    raise ValueError(f"{label} contains a nested .control block.")
                in_control = True
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"{label} contains an unmatched .endc.")
                in_control = False
                continue
            if in_control or line.startswith("."):
                continue
            if line.startswith("+"):
                raise ValueError(f"{label} contains unsupported continuation syntax.")
            tokens = line.split()
            reference = tokens[0].casefold()
            if reference in result:
                raise ValueError(f"{label} contains duplicate device reference {tokens[0]}.")
            result[reference] = tokens
        if in_control:
            raise ValueError(f"{label} has an unterminated .control block.")
        return result

    def non_device_structure(deck: str, label: str) -> list[str]:
        """Capture SPICE directives and control commands, excluding devices."""
        structure: list[str] = []
        in_control = False
        control_seen = False
        for line_number, raw in enumerate(deck.splitlines(), start=1):
            line = raw.strip()
            if not line or line.startswith("*"):
                continue
            folded = " ".join(line.split()).casefold()
            if folded == ".control":
                if in_control or control_seen:
                    raise ValueError(f"{label} contains duplicate or nested .control blocks.")
                in_control = True
                control_seen = True
                structure.append(".control")
                continue
            if folded == ".endc":
                if not in_control:
                    raise ValueError(f"{label} contains an unmatched .endc.")
                in_control = False
                structure.append(".endc")
                continue
            if line.startswith("+"):
                raise ValueError(f"{label} contains unsupported continuation syntax.")
            if in_control or line.startswith("."):
                structure.append(folded)
        if in_control:
            raise ValueError(f"{label} has an unterminated .control block.")
        return structure

    original = inventory(original_deck_text, "original deck")
    candidate = inventory(candidate_deck_text, "candidate deck")

    # The candidate generator is allowed to add only its three measurement
    # commands to the original .control block. All other directives and
    # simulator commands must remain unchanged; otherwise a changed model,
    # option, include, analysis, or control command could evade device checks.
    candidate_structure = non_device_structure(candidate_deck_text, "candidate deck")
    expected_measurement_commands = [
        f"let tia_cut_port_voltage = v({selected['candidate_break_port']['terminal_positive']}) - v({selected['candidate_break_port']['terminal_negative']})".casefold(),
        f"let tia_cut_source_current = i(v_tia_inj_{loop_id})".casefold(),
        f"wrdata vendor_tia_voltage_injection_{loop_id}_ac.dat frequency tia_cut_port_voltage tia_cut_source_current".casefold(),
    ]
    for command in expected_measurement_commands:
        normalized = " ".join(command.split())
        if candidate_structure.count(normalized) != 1:
            raise ValueError(
                "Candidate non-device structure is missing or duplicates an expected measurement command."
            )
        candidate_structure.remove(normalized)
    if candidate_structure != non_device_structure(original_deck_text, "original deck"):
        raise ValueError(
            "Candidate non-device structure changed or is missing from the original deck."
        )

    for reference in selected_refs:
        if reference not in original:
            raise ValueError(f"Original audited feedback element {reference} is missing.")
        if reference in candidate:
            raise ValueError(f"Selected feedback element {reference} remains in candidate deck.")
    for loop in audit["loops"]:
        if loop["loop_id"].casefold() == loop_id.casefold():
            continue
        for branch in loop["candidate_break_port"]["branches"]:
            key = branch["reference"].casefold()
            if candidate.get(key) != original.get(key):
                raise ValueError(
                    f"Non-selected feedback element {branch['reference']} changed or is missing."
                )

    # The cut operation may remove only the selected feedback branch and add
    # only its own injection source and DC-restoration resistor. All remaining
    # devices—including supplies, drivers, loads, copper network and amplifier
    # instances—must be identical to the original deck.
    positive = selected["candidate_break_port"]["terminal_positive"]
    negative = selected["candidate_break_port"]["terminal_negative"]
    source_ref = f"v_tia_inj_{loop_id}".casefold()
    restore_ref = f"r_tia_dc_restore_{loop_id}".casefold()
    selected_refs = {
        branch["reference"].casefold()
        for branch in selected["candidate_break_port"]["branches"]
    }
    allowed_additions = {source_ref, restore_ref}
    unexpected_additions = set(candidate).difference(original) - allowed_additions
    if unexpected_additions:
        raise ValueError(
            f"Candidate contains unexpected added devices: {sorted(unexpected_additions)}."
        )
    for reference, tokens in original.items():
        if reference in selected_refs:
            continue
        if candidate.get(reference) != tokens:
            raise ValueError(
                f"Non-selected device {tokens[0]} changed or is missing from candidate deck."
            )

    positive = selected["candidate_break_port"]["terminal_positive"]
    negative = selected["candidate_break_port"]["terminal_negative"]
    source_ref = f"v_tia_inj_{loop_id}".casefold()
    restore_ref = f"r_tia_dc_restore_{loop_id}".casefold()
    source = candidate.get(source_ref)
    restore = candidate.get(restore_ref)
    if source is None or len(source) != 7 or source[0][0:1].casefold() != "v":
        raise ValueError("Candidate injection source is missing or malformed.")
    if (
        source[1].casefold() != positive.casefold()
        or source[2].casefold() != negative.casefold()
        or source[3].casefold() != "dc"
        or float(source[4]) != 0.0
        or source[5].casefold() != "ac"
        or not math.isfinite(float(source[6]))
        or float(source[6]) <= 0.0
    ):
        raise ValueError("Candidate injection source polarity or DC/AC settings differ from audited contract.")
    if restore is None or len(restore) != 4 or restore[0][0:1].casefold() != "r":
        raise ValueError("Candidate DC-restoration resistor is missing or malformed.")
    if restore[1].casefold() != positive.casefold() or restore[2].casefold() != negative.casefold():
        raise ValueError("Candidate DC-restoration resistor endpoints differ from audited port.")
    try:
        resistance = float(restore[3])
    except ValueError:
        raise ValueError("Candidate DC-restoration resistance must be a numeric literal.") from None
    if not math.isfinite(resistance) or resistance <= 0:
        raise ValueError("Candidate DC-restoration resistance must be positive and finite.")

    return {
        "schema": "n2s.vendor-tia-voltage-injection-candidate-validation/v1",
        "valid": True,
        "loop_id": selected["loop_id"],
        "selected_feedback_elements_removed": sorted(selected_refs),
        "non_selected_feedback_elements_preserved": sum(
            len(loop["candidate_break_port"]["branches"])
            for loop in audit["loops"] if loop["loop_id"].casefold() != loop_id.casefold()
        ),
        "injection_source": {
            "reference": source[0],
            "positive_node": source[1],
            "negative_node": source[2],
            "dc_voltage_v": float(source[4]),
            "ac_voltage_v": float(source[6]),
            "orientation_matches_audit": True,
        },
        "dc_restoration": {
            "reference": restore[0],
            "positive_node": restore[1],
            "negative_node": restore[2],
            "resistance_ohm": resistance,
        },
        "structural_validation_only": True,
        "operating_point_equivalence_verified": False,
        "non_injected_loop_termination_adequacy_verified": False,
        "return_ratio_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "interpretation": (
            "The candidate matches the audited single-port structural contract. "
            "This does not establish electrical validity of the loop break or stability."
        ),
    }


def generate_vendor_tia_voltage_injection_cut_deck(
    deck_text: str,
    deck_report: dict[str, Any],
    loop_id: str,
    *,
    dc_restoration_resistance_ohm: float = 1e9,
    ac_injection_voltage_v: float = 1.0,
) -> tuple[str, dict[str, Any]]:
    """Create a single-port voltage-injection candidate from an audited TIA deck.

    The selected loop's complete parallel R/C feedback branch is removed. A
    zero-DC AC voltage source is placed across the audited port terminals, in
    parallel with a high-value DC-restoration resistor. Every other feedback
    branch and all other circuit devices are retained unchanged.

    This is an experiment-deck constructor, not a Tian return-ratio extractor:
    source-current polarity, bias equality, amplifier model validity, other-loop
    termination adequacy, and base-network stability still require independent
    validation. The report exposes raw port voltage and source current only.
    """
    if not isinstance(loop_id, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", loop_id):
        raise ValueError("loop_id must be a simple audited loop identifier.")
    for name, value in (
        ("dc_restoration_resistance_ohm", dc_restoration_resistance_ohm),
        ("ac_injection_voltage_v", ac_injection_voltage_v),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number.")
    if dc_restoration_resistance_ohm <= 0 or ac_injection_voltage_v <= 0:
        raise ValueError("DC restoration resistance and AC injection amplitude must be positive.")

    audit = audit_vendor_tia_feedback_topology(deck_text, deck_report)
    matches = [item for item in audit["loops"] if item["loop_id"].casefold() == loop_id.casefold()]
    if len(matches) != 1:
        raise ValueError(f"loop_id {loop_id!r} does not identify exactly one audited feedback port.")
    port = matches[0]["candidate_break_port"]
    branches = port["branches"]
    interrupted = {branch["reference"].casefold() for branch in branches}
    source_ref = f"V_TIA_INJ_{loop_id}"
    restoration_ref = f"R_TIA_DC_RESTORE_{loop_id}"
    occupied = set()
    control_count = 0
    endc_count = 0
    ac_command_count = 0
    in_control = False
    output_lines: list[str] = []
    removed: set[str] = set()
    for raw_line in deck_text.splitlines():
        stripped = raw_line.strip()
        folded = stripped.casefold()
        if folded == ".control":
            control_count += 1
            if control_count != 1 or in_control:
                raise ValueError("Voltage-injection deck requires exactly one balanced .control block.")
            in_control = True
            output_lines.append(raw_line)
            continue
        if folded == ".endc":
            endc_count += 1
            if not in_control or endc_count != 1:
                raise ValueError("Source deck contains an unmatched or duplicate .endc.")
            in_control = False
            output_lines.append(raw_line)
            continue
        if not in_control and stripped and not stripped.startswith("*") and not stripped.startswith("."):
            tokens = stripped.split()
            ref = tokens[0].casefold()
            if ref in occupied:
                raise ValueError(f"Duplicate device reference {tokens[0]!r} in source deck.")
            occupied.add(ref)
            if ref in interrupted:
                removed.add(ref)
                continue
        if in_control and re.fullmatch(r"ac\s+dec\s+100\s+1\s+100meg", folded):
            ac_command_count += 1
            output_lines.append(raw_line)
            positive = port["terminal_positive"]
            negative = port["terminal_negative"]
            output_lines.extend([
                f"let tia_cut_port_voltage = v({positive}) - v({negative})",
                f"let tia_cut_source_current = i({source_ref})",
                f'wrdata vendor_tia_voltage_injection_{loop_id}_ac.dat frequency tia_cut_port_voltage tia_cut_source_current',
            ])
            continue
        output_lines.append(raw_line)

    if control_count != 1 or endc_count != 1 or in_control:
        raise ValueError("Source deck must contain exactly one balanced .control/.endc block.")
    if ac_command_count != 1:
        raise ValueError("Source deck must contain one supported AC analysis command.")
    if removed != interrupted:
        missing = sorted(interrupted - removed)
        raise ValueError(f"Could not locate every audited feedback element for removal: {missing}.")
    if source_ref.casefold() in occupied or restoration_ref.casefold() in occupied:
        raise ValueError("Generated injection or restoration reference collides with an existing device.")
    positive = port["terminal_positive"]
    negative = port["terminal_negative"]
    insertion = [
        f"{restoration_ref} {positive} {negative} {float(dc_restoration_resistance_ohm):.12g}",
        f"{source_ref} {positive} {negative} DC 0 AC {float(ac_injection_voltage_v):.12g}",
    ]
    control_index = next((i for i, line in enumerate(output_lines) if line.strip().casefold() == ".control"), None)
    if control_index is None:
        raise ValueError("Source deck .control insertion point is missing.")
    output_lines[control_index:control_index] = insertion
    generated = "\n".join(output_lines)
    if not generated.endswith("\n"):
        generated += "\n"
    return generated, {
        "schema": "n2s.vendor-tia-voltage-injection-cut-deck/v1",
        "loop_id": loop_id,
        "port_id": port["port_id"],
        "positive_terminal": positive,
        "negative_terminal": negative,
        "interrupted_element_references": [branch["reference"] for branch in branches],
        "dc_restoration": {
            "reference": restoration_ref,
            "resistance_ohm": float(dc_restoration_resistance_ohm),
            "dc_source_voltage_v": 0.0,
        },
        "injection_source": {
            "reference": source_ref,
            "positive_node": positive,
            "negative_node": negative,
            "dc_voltage_v": 0.0,
            "ac_voltage_v": float(ac_injection_voltage_v),
            "current_sign_convention": f"positive {source_ref} current flows from {positive} to {negative}",
        },
        "raw_measurements": {
            "port_voltage": f"V({positive}) - V({negative})",
            "source_current": f"I({source_ref})",
            "data_file": f"vendor_tia_voltage_injection_{loop_id}_ac.dat",
        },
        "remaining_feedback_ports_unchanged": True,
        "simulation_performed": False,
        "return_ratio_measured": False,
        "operating_point_match_verified": False,
        "non_injected_loop_terminations_verified": False,
        "all_loops_nulled_base_stability": "not_verified",
        "stability_conclusion": "not_provided",
        "interpretation": (
            "Generated a topology-bound single-port voltage-injection candidate. "
            "The selected parallel feedback branch is removed and a DC-restoration "
            "resistor plus zero-DC AC source span its audited terminals. Other "
            "feedback branches are retained. Raw source current and port voltage "
            "are exported; this is not a return-ratio or stability measurement."
        ),
    }
