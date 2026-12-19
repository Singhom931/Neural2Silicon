from pathlib import Path
import shutil

import numpy as np
import pytest


def _eight_port_reference_parameters():
    gains = np.eye(8, dtype=np.float64) * 1.4
    for row in range(8):
        for column in range(8):
            if row != column:
                gains[row, column] = 0.025 * ((row + 1) - (column + 1)) / 8.0
    poles = np.full((8, 8), 2e4, dtype=np.float64)
    poles += np.arange(64, dtype=np.float64).reshape(8, 8) * 100.0
    return gains, poles


def test_generate_coupled_multiport_reference_decks_builds_eight_basis_runs():
    from n2s.backend.pcb_multiport import generate_coupled_multiport_reference_decks

    gains, poles = _eight_port_reference_parameters()
    reference = generate_coupled_multiport_reference_decks(gains, poles)
    assert reference["schema"] == "n2s.coupled-multiport-reference-decks/v1"
    assert reference["dimension"] == 8
    assert len(reference["decks"]) == 8
    for excited, deck in enumerate(reference["decks"]):
        assert f"VTEST_{excited + 1} inj_{excited + 1} 0 DC 0 AC 1" in deck
        for other in range(8):
            if other != excited:
                assert f"VTEST_{other + 1} inj_{other + 1} 0 DC 0 AC 0" in deck
        assert "B_RETURN_8" in deck
        assert "wrdata coupled_multiport_ac.dat" in deck
    assert reference["simulation_performed"] is False
    assert reference["measurement_kind"] == "controlled_transfer_matrix"
    assert reference["loop_gain_extracted"] is False
    assert reference["return_ratio_matrix_extracted"] is False
    assert reference["all_loops_nulled_base_stability"] == "not_verified"
    assert reference["hardware_qualification"] is False


@pytest.mark.parametrize(
    ("gains", "poles", "message"),
    [
        (np.ones((2, 3)), np.ones((2, 3)), "square matrix"),
        (np.ones((1, 1)), np.ones((1, 1)), "dimension 2 through 8"),
        (np.ones((9, 9)), np.ones((9, 9)), "dimension 2 through 8"),
        (np.ones((2, 2)), np.array([[1.0, 0.0], [1.0, 1.0]]), "positive finite"),
    ],
)
def test_generate_coupled_multiport_reference_rejects_invalid_matrices(gains, poles, message):
    from n2s.backend.pcb_multiport import generate_coupled_multiport_reference_decks

    with pytest.raises(ValueError, match=message):
        generate_coupled_multiport_reference_decks(gains, poles)


def test_derive_passive_rc_state_matrix_matches_known_coupled_model():
    from n2s.backend.pcb_frontend import (
        analyze_linear_base_poles,
        derive_passive_rc_state_matrix,
    )

    conductance = np.array([[3.0, -1.0], [-1.0, 2.0]]) * 1e-3
    capacitance = np.array([[2.0, 0.25], [0.25, 1.0]]) * 1e-6
    result = derive_passive_rc_state_matrix(
        conductance, capacitance, node_names=("sum_p", "sum_n")
    )
    expected = -np.linalg.solve(capacitance, conductance)
    assert result["schema"] == "n2s.passive-rc-state-model/v1"
    assert result["node_names"] == ["sum_p", "sum_n"]
    assert np.allclose(result["state_matrix_per_s"], expected)
    assert result["classification"] == "asymptotically_stable"
    assert all(result["passivity_checks"].values())
    assert result["topology_inferred_from_spice"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"

    independent = analyze_linear_base_poles(expected)
    assert np.allclose(
        [pole["real"] + 1j * pole["imag"] for pole in result["poles_per_s"]],
        [pole["real"] + 1j * pole["imag"] for pole in independent["poles_per_s"]],
    )


@pytest.mark.parametrize(
    ("conductance", "capacitance", "message"),
    [
        (np.array([[1.0, 0.5], [0.0, 1.0]]), np.eye(2), "Conductance matrix must be symmetric"),
        (np.diag([1.0, -1.0]), np.eye(2), "Conductance matrix must be positive definite"),
        (np.eye(2), np.diag([1.0, 0.0]), "Capacitance matrix must be positive definite"),
        (np.eye(2), np.array([[1.0, 0.2], [0.0, 1.0]]), "Capacitance matrix must be symmetric"),
    ],
)
def test_derive_passive_rc_state_matrix_rejects_non_passive_or_singular_models(
    conductance, capacitance, message
):
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrix

    with pytest.raises(ValueError, match=message):
        derive_passive_rc_state_matrix(conductance, capacitance)


def test_derive_passive_rc_state_matrix_rejects_invalid_node_names():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrix

    with pytest.raises(ValueError, match="node_names"):
        derive_passive_rc_state_matrix(np.eye(2), np.eye(2), node_names=("same", "same"))


def test_generate_passive_rc_ngspice_deck_matches_nodal_matrices():
    from n2s.backend.pcb_frontend import (
        derive_passive_rc_state_matrix,
        generate_passive_rc_ngspice_pole_deck,
    )

    conductance = np.array([[3.0, -1.0], [-1.0, 2.0]]) * 1e-3
    capacitance = np.array([[2.0, -0.25], [-0.25, 1.0]]) * 1e-6
    deck = generate_passive_rc_ngspice_pole_deck(
        conductance, capacitance, output_node_names=("sum_p", "sum_n")
    )
    model = derive_passive_rc_state_matrix(conductance, capacitance)
    assert deck["schema"] == "n2s.passive-rc-ngspice-pole-deck/v1"
    assert deck["state_model"]["state_matrix_per_s"] == model["state_matrix_per_s"]
    assert "RCOUP_1_2 sum_p sum_n" in deck["deck"]
    assert "CCOUP_1_2 sum_p sum_n" in deck["deck"]
    assert "ITEST 0 sum_p DC 0 AC 1" in deck["deck"]
    assert "pz sum_p 0 0 sum_p cur pol" in deck["deck"]
    assert "print all" in deck["deck"]
    assert deck["all_loops_nulled_base_stability"] == "not_verified"


@pytest.mark.parametrize(
    ("conductance", "capacitance"),
    [
        (np.array([[1.0, 2.0], [2.0, 1.0]]), np.eye(2)),
        (np.eye(2), np.array([[1.0, 2.0], [2.0, 1.0]])),
    ],
)
def test_generate_passive_rc_ngspice_deck_rejects_non_passive_branch_realization(
    conductance, capacitance
):
    from n2s.backend.pcb_frontend import generate_passive_rc_ngspice_pole_deck

    with pytest.raises(ValueError, match="positive definite|diagonal terms must dominate"):
        generate_passive_rc_ngspice_pole_deck(conductance, capacitance)


def test_generate_passive_rc_ngspice_deck_rejects_invalid_names():
    from n2s.backend.pcb_frontend import generate_passive_rc_ngspice_pole_deck

    with pytest.raises(ValueError, match="node names"):
        generate_passive_rc_ngspice_pole_deck(
            np.eye(2), np.eye(2), output_node_names=("n1", "bad node")
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_passive_rc_poles_match_nodal_state_matrix(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_passive_rc_ngspice_pole_deck,
        run_passive_rc_ngspice_pole_analysis,
    )

    conductance = np.array([[3.0, -1.0], [-1.0, 2.0]]) * 1e-3
    capacitance = np.array([[2.0, -0.25], [-0.25, 1.0]]) * 1e-6
    deck = generate_passive_rc_ngspice_pole_deck(conductance, capacitance)
    result = run_passive_rc_ngspice_pole_analysis(deck, tmp_path / "passive-rc-poles")
    assert result["simulation_performed"] is True
    assert result["pole_match"] is True
    assert result["pole_analysis_scope"] == "passive_rc_nodal_network_only"
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert result["hardware_qualification"] is False
    assert len(result["ngspice_poles_per_s"]) == 2


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_coupled_eight_port_reference_recovers_full_complex_matrix(tmp_path):
    from n2s.backend.pcb_multiport import (
        generate_coupled_multiport_reference_decks,
        run_coupled_multiport_reference_analysis,
    )

    gains, poles = _eight_port_reference_parameters()
    reference = generate_coupled_multiport_reference_decks(
        gains, poles, start_frequency_hz=10.0, stop_frequency_hz=1e5,
        points_per_decade=10,
    )
    result = run_coupled_multiport_reference_analysis(reference, tmp_path / "multiport")
    assert result["reference_match"] is True
    assert result["simulation_performed"] is True
    assert result["dimension"] == 8
    assert len(result["excitation_runs"]) == 8
    measured = (
        np.asarray(result["measured_matrix_real"], dtype=np.float64)
        + 1j * np.asarray(result["measured_matrix_imag"], dtype=np.float64)
    )
    assert measured.shape == (41, 8, 8)
    assert np.max(np.abs(measured[:, 0, 1])) > 1e-3
    assert result["maximum_absolute_matrix_error"] < 2e-7
    assert result["measurement_kind"] == "controlled_transfer_matrix"
    assert result["loop_gain_extracted"] is False
    assert result["return_ratio_matrix_extracted"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert result["hardware_qualification"] is False
    assert (tmp_path / "multiport" / "coupled_multiport_reference_report.json").is_file()



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_dc_restored_feedback_runner_fails_when_op_probe_is_missing(tmp_path, monkeypatch):
    from n2s.backend import spice

    original = spice.run_ngspice
    calls = 0

    def run_with_missing_probe(deck_path, output_dir):
        nonlocal calls
        result = original(deck_path, output_dir)
        calls += 1
        if calls == 1:
            result = dict(result)
            result["all_output_voltages_parsed"] = False
            result["output_voltages"] = {}
        return result

    monkeypatch.setattr(spice, "run_ngspice", run_with_missing_probe)
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    with pytest.raises(RuntimeError, match="operating-point"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            reference, tmp_path / "missing-op-probe"
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_dc_restored_feedback_reference_reports_zero_injection_and_restoration_current(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    # The runner must validate the actual source pair and DC restoration topology,
    # not only count device-name prefixes.
    wrong_source = dict(reference)
    wrong_source["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    wrong_source["voltage_injection_decks"][0] = wrong_source["voltage_injection_decks"][0].replace(
        "V_INJ_1 port_src_1 port_ret_1 DC 0 AC 1",
        "V_INJ_1 port_src_1 0 DC 0 AC 1",
    )
    with pytest.raises(ValueError, match="invalid V_INJ_1 source topology"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_source, tmp_path / "bad-source-topology"
        )
    wrong_restore = dict(reference)
    wrong_restore["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    wrong_restore["voltage_injection_decks"][0] = wrong_restore["voltage_injection_decks"][0].replace(
        "R_RESTORE_1 port_ret_1 REF 1000",
        "R_RESTORE_1 port_ret_1 0 1000",
    )
    with pytest.raises(ValueError, match="must connect port_ret_1 to REF"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_restore, tmp_path / "bad-restoration-topology"
        )
    malformed_source = dict(reference)
    malformed_source["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    malformed_source["voltage_injection_decks"][0] = malformed_source["voltage_injection_decks"][0].replace(
        "V_INJ_1 port_src_1 port_ret_1 DC 0 AC 1",
        "V_INJ_1 port_src_1 port_ret_1 DC 0 1",
    )
    with pytest.raises(ValueError, match="invalid V_INJ_1 source topology or DC/AC declaration"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            malformed_source, tmp_path / "malformed-source-declaration"
        )
    wrong_vref = dict(reference)
    wrong_vref["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    wrong_vref["voltage_injection_decks"][0] = wrong_vref["voltage_injection_decks"][0].replace(
        "VREF REF 0 DC 0.5",
        "VREF REF 1 DC 0.5",
    )
    with pytest.raises(ValueError, match="VREF source to ground"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_vref, tmp_path / "bad-reference-source-return"
        )
    wrong_metadata = dict(reference)
    wrong_metadata["injection_contract"] = dict(reference["injection_contract"])
    wrong_metadata["injection_contract"]["dc_source_value_v"] = 0.01
    with pytest.raises(ValueError, match="injection_contract"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_metadata, tmp_path / "bad-contract-metadata"
        )
    wrong_resistance = dict(reference)
    wrong_resistance["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    wrong_resistance["voltage_injection_decks"][0] = wrong_resistance["voltage_injection_decks"][0].replace(
        "R_RESTORE_1 port_ret_1 REF 1000",
        "R_RESTORE_1 port_ret_1 REF 500",
    )
    with pytest.raises(ValueError, match="differs from the declared injection resistance"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_resistance, tmp_path / "mismatched-restoration-resistance"
        )
    wrong_pattern = dict(reference)
    wrong_pattern["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    wrong_pattern["voltage_injection_decks"][0] = wrong_pattern["voltage_injection_decks"][0].replace(
        "V_INJ_1 port_src_1 port_ret_1 DC 0 AC 1",
        "V_INJ_1 port_src_1 port_ret_1 DC 0 AC 0",
    )
    with pytest.raises(ValueError, match="unit-basis AC source pattern"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            wrong_pattern, tmp_path / "bad-excitation-pattern"
        )
    result = run_dc_restored_coupled_feedback_port_reference_analysis(
        reference, tmp_path / "dc-restored-contract"
    )

    assert result["reference_match"] is True
    assert result["operating_point_match"] is True
    assert result["injection_source_dc_voltage_match"] is True
    assert result["injection_source_dc_voltage_maximum_absolute_v"] <= 2e-7
    assert result["restoration_current_maximum_absolute_a"] <= (
        2e-7 / reference["injection_resistance_ohm"]
    )
    for check in result["dc_checks"]:
        assert set(check["injection_source_dc_voltage_v"]) == {
            "port_1_v", "port_2_v"
        }
        assert set(check["restoration_current_a"]) == {
            "port_1_a", "port_2_a"
        }


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_dc_restored_feedback_reference_rejects_nonzero_injection_source_bias(
    tmp_path, monkeypatch
):
    from n2s.backend import spice

    original = spice.run_ngspice
    calls = 0

    def run_with_dc_source_error(deck_path, output_dir):
        nonlocal calls
        result = original(deck_path, output_dir)
        calls += 1
        if calls == 1:
            result = dict(result)
            result["output_voltages"] = dict(result["output_voltages"])
            result["output_voltages"]["port_src_1"] = (
                float(result["output_voltages"]["port_ret_1"]) + 1e-3
            )
        return result

    monkeypatch.setattr(spice, "run_ngspice", run_with_dc_source_error)
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    with pytest.raises(RuntimeError, match="zero-DC source condition"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            reference, tmp_path / "bad-source-bias"
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_dc_restored_feedback_reference_rejects_restoration_current_leakage(
    tmp_path, monkeypatch
):
    from n2s.backend import spice

    original = spice.run_ngspice
    calls = 0

    def run_with_restoration_current(deck_path, output_dir):
        nonlocal calls
        result = original(deck_path, output_dir)
        calls += 1
        if calls == 1:
            result = dict(result)
            result["output_voltages"] = dict(result["output_voltages"])
            result["output_voltages"]["port_ret_1"] = (
                float(result["output_voltages"]["port_ret_1"]) + 0.1
            )
            result["output_voltages"]["port_src_1"] = (
                float(result["output_voltages"]["port_src_1"]) + 0.1
            )
        return result

    monkeypatch.setattr(spice, "run_ngspice", run_with_restoration_current)
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    with pytest.raises(RuntimeError, match="restoration path carries unexpected current"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            reference, tmp_path / "restoration-current-leak"
        )








def test_dc_restored_feedback_reference_rejects_unexpected_topology_devices(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    for extra_line, message in (
        ("R_BYPASS port_src_1 REF 1k", "device inventory mismatch"),
        ("G_EXTRA port_src_1 REF port_src_2 REF 1m", "Unsupported topology-bearing device"),
        (".include \"extra.lib\"", "Unsupported topology-bearing directive"),
    ):
        malformed = dict(reference)
        malformed["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
        malformed["voltage_injection_decks"][0] = malformed["voltage_injection_decks"][0].replace(
            ".control", extra_line + "\n.control", 1
        )
        with pytest.raises(ValueError, match=message):
            run_dc_restored_coupled_feedback_port_reference_analysis(
                malformed, tmp_path / ("unexpected-" + str(abs(hash(extra_line))))
            )


def test_dc_restored_feedback_reference_rejects_changed_declared_gain(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks()
    malformed = dict(reference)
    malformed["voltage_injection_decks"] = list(reference["voltage_injection_decks"])
    malformed["voltage_injection_decks"][0] = malformed["voltage_injection_decks"][0].replace(
        "E_MAP_1_1 pre_1_1 0 port_src_1 0 2",
        "E_MAP_1_1 pre_1_1 0 port_src_1 0 3",
        1,
    )
    with pytest.raises(ValueError, match="does not match the declared gain"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            malformed, tmp_path / "changed-gain"
        )


def test_sequential_tian_deck_auditor_rejects_mismatched_pair_source_inventory(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "V_INJ_1 src ret DC 0 AC 1\nI_INJ_1 0 ret DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "V_INJ_1 src ret DC 0 AC 0\nI_INJ_1 0 ret DC 0 AC 1\n",
        encoding="utf-8",
    )
    result = _audit_sequential_tian_deck_pair(
        voltage, current, loop_name="loop_1",
        voltage_source_ref="V_INJ_1", current_source_ref="I_INJ_1", neutralized_source_refs=[],
    )
    assert result["source_declarations_checked"] is True
    assert result["deck_pair_inventory_matches"] is True

    current.write_text(
        "V_INJ_1 src ret DC 0 AC 0\nI_INJ_2 0 ret DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different injection source inventories"):
        _audit_sequential_tian_deck_pair(
            voltage, current, loop_name="loop_1",
            voltage_source_ref="V_INJ_1", current_source_ref="I_INJ_1", neutralized_source_refs=[],
        )


def test_sequential_tian_deck_auditor_rejects_nonzero_dc_or_bad_ac_polarity(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "V_INJ_1 src ret DC 0.01 AC 1\nI_INJ_1 0 ret DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "V_INJ_1 src ret DC 0 AC 0\nI_INJ_1 0 ret DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be DC 0 AC 1"):
        _audit_sequential_tian_deck_pair(
            voltage, current, loop_name="loop_1",
            voltage_source_ref="V_INJ_1", current_source_ref="I_INJ_1", neutralized_source_refs=[],
        )


def test_sequential_tian_deck_auditor_requires_prior_sources_to_be_nulled(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "V_INJ_1 a b DC 0 AC 0\nI_INJ_1 0 b DC 0 AC 0\n"
        "V_INJ_2 c d DC 0 AC 1\nI_INJ_2 0 d DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "V_INJ_1 a b DC 0 AC 0\nI_INJ_1 0 b DC 0 AC 0\n"
        "V_INJ_2 c d DC 0 AC 0\nI_INJ_2 0 d DC 0 AC 1\n",
        encoding="utf-8",
    )
    result = _audit_sequential_tian_deck_pair(
        voltage, current, loop_name="loop_2",
        voltage_source_ref="V_INJ_2", current_source_ref="I_INJ_2", neutralized_source_refs=["V_INJ_1"],
    )
    assert result["neutralized_source_refs"] == ["V_INJ_1"]

    voltage.write_text(
        voltage.read_text(encoding="utf-8").replace("V_INJ_1 a b DC 0 AC 0", "V_INJ_1 a b DC 0 AC 1"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not AC-nulled"):
        _audit_sequential_tian_deck_pair(
            voltage, current, loop_name="loop_2",
            voltage_source_ref="V_INJ_2", current_source_ref="I_INJ_2", neutralized_source_refs=["V_INJ_1"],
        )




def test_sequential_tian_deck_auditor_checks_matched_pair_and_source_states(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    common = (
        "RLOAD out 0 1k\n"
        "R_FB_1 out nfb 10k\n"
    )
    voltage.write_text(
        common
        + "V_INJ_1 port_a port_b DC 0 AC 1\n"
        + "I_INJ_1 port_b port_a DC 0 AC 0\n"
        + "V_INJ_2 port_c port_d DC 0 AC 0\n"
        + "I_INJ_2 port_d port_c DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        common
        + "V_INJ_1 port_a port_b DC 0 AC 0\n"
        + "I_INJ_1 port_b port_a DC 0 AC 1\n"
        + "V_INJ_2 port_c port_d DC 0 AC 0\n"
        + "I_INJ_2 port_d port_c DC 0 AC 0\n",
        encoding="utf-8",
    )
    result = _audit_sequential_tian_deck_pair(
        voltage, current,
        loop_name="loop_1",
        voltage_source_ref="V_INJ_1",
        current_source_ref="I_INJ_1",
        neutralized_source_refs=[],
    )
    assert result["deck_pair_inventory_matches"] is True
    assert result["deck_non_source_structure_matches"] is True

    current.write_text(
        current.read_text(encoding="utf-8").replace("R_FB_1 out nfb 10k", "R_FB_1 out nfb 20k"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="differ outside injection source declarations"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_1",
            voltage_source_ref="V_INJ_1",
            current_source_ref="I_INJ_1",
            neutralized_source_refs=[],
        )


def test_sequential_tian_deck_auditor_requires_paired_source_orientation_to_be_declared_consistently(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "V_INJ_1 port_a port_b DC 0 AC 1\n"
        "I_INJ_1 port_b port_a DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "V_INJ_1 port_a port_b DC 0 AC 0\n"
        "I_INJ_1 port_b port_a DC 0 AC 1\n",
        encoding="utf-8",
    )
    result = _audit_sequential_tian_deck_pair(
        voltage, current,
        loop_name="loop_1",
        voltage_source_ref="V_INJ_1",
        current_source_ref="I_INJ_1",
        neutralized_source_refs=[],
    )
    assert result["source_declarations_checked"] is True



@pytest.mark.parametrize(
    "voltage_line,current_line",
    [
        ("V_INJ_1 port_a port_b DC 0 AC 1", "V_INJ_1 port_x port_b DC 0 AC 0"),
        ("I_INJ_1 port_b port_a DC 0 AC 0", "I_INJ_1 port_a port_b DC 0 AC 1"),
    ],
)
def test_sequential_tian_deck_auditor_rejects_changed_source_terminals(tmp_path, voltage_line, current_line):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    if voltage_line.startswith("V_INJ_"):
        voltage_text = voltage_line + "\nI_INJ_1 port_b port_a DC 0 AC 0\n"
    else:
        voltage_text = "V_INJ_1 port_a port_b DC 0 AC 1\n" + voltage_line + "\n"
    if current_line.startswith("V_INJ_"):
        current_text = current_line + "\nI_INJ_1 port_b port_a DC 0 AC 1\n"
    else:
        current_text = "V_INJ_1 port_a port_b DC 0 AC 0\n" + current_line + "\n"
    voltage.write_text(voltage_text, encoding="utf-8")
    current.write_text(current_text, encoding="utf-8")
    with pytest.raises(ValueError, match="different terminal nodes or polarity"):
        _audit_sequential_tian_deck_pair(
            voltage, current, loop_name="loop_1",
            voltage_source_ref="V_INJ_1", current_source_ref="I_INJ_1",
            neutralized_source_refs=[],
        )


def test_sequential_tian_deck_auditor_requires_target_current_source_to_be_excited(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "V_INJ_1 a b DC 0 AC 1\nI_INJ_1 b a DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "V_INJ_1 a b DC 0 AC 0\nI_INJ_1 b a DC 0 AC 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Target current source"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_1",
            voltage_source_ref="V_INJ_1",
            current_source_ref="I_INJ_1",
            neutralized_source_refs=[],
        )


def test_sequential_tian_deck_auditor_rejects_unexpected_nonzero_current_sources(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    common_v = "V_INJ_1 a b DC 0 AC 1\nV_INJ_2 c d DC 0 AC 0\n"
    common_i = "I_INJ_1 b a DC 0 AC 0\nI_INJ_2 d c DC 0 AC 0\n"
    voltage.write_text(common_v + common_i, encoding="utf-8")
    current.write_text(
        "V_INJ_1 a b DC 0 AC 0\nV_INJ_2 c d DC 0 AC 0\n"
        "I_INJ_1 b a DC 0 AC 1\nI_INJ_2 d c DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-target current source I_INJ_2"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_1",
            voltage_source_ref="V_INJ_1",
            current_source_ref="I_INJ_1",
            neutralized_source_refs=[],
        )

def test_linear_base_pole_analysis_classifies_stable_unstable_and_marginal_models():
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    stable = analyze_linear_base_poles(np.array([
        [-10.0, 0.0],
        [0.0, -2.0],
    ]))
    assert stable["classification"] == "asymptotically_stable"
    assert stable["all_poles_strictly_left_of_tolerance"] is True

    unstable = analyze_linear_base_poles(np.array([
        [-10.0, 0.0],
        [0.0, 0.25],
    ]))
    assert unstable["classification"] == "unstable"
    assert unstable["all_poles_strictly_left_of_tolerance"] is False

    marginal = analyze_linear_base_poles(np.array([
        [-10.0, 0.0],
        [0.0, -1e-10],
    ]))
    assert marginal["classification"] == "marginal_or_unresolved"
    assert marginal["all_poles_strictly_left_of_tolerance"] is False


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([]),
        np.ones((2, 3)),
        np.array([[np.nan]]),
    ],
)
def test_linear_base_pole_analysis_rejects_invalid_state_matrices(matrix):
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    with pytest.raises(ValueError, match="state_matrix"):
        analyze_linear_base_poles(matrix)


def test_linear_base_pole_analysis_rejects_invalid_tolerance():
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    with pytest.raises(ValueError, match="stability_tolerance"):
        analyze_linear_base_poles(np.array([[-1.0]]), stability_tolerance_per_s=-1.0)



def test_linear_base_pole_analysis_reports_complex_conjugate_and_repeated_poles():
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    oscillatory = analyze_linear_base_poles(np.array([
        [-2.0, -5.0],
        [5.0, -2.0],
    ]))
    assert oscillatory["classification"] == "asymptotically_stable"
    poles = oscillatory["poles_per_s"]
    assert len(poles) == 2
    assert poles[0]["real"] == pytest.approx(-2.0)
    assert poles[1]["real"] == pytest.approx(-2.0)
    assert poles[0]["imag"] == pytest.approx(-5.0)
    assert poles[1]["imag"] == pytest.approx(5.0)
    assert oscillatory["state_matrix_per_s"] == [[-2.0, -5.0], [5.0, -2.0]]

    repeated = analyze_linear_base_poles(np.diag([-3.0, -3.0]))
    assert repeated["classification"] == "asymptotically_stable"
    assert [pole["real"] for pole in repeated["poles_per_s"]] == [-3.0, -3.0]
    assert [pole["imag"] for pole in repeated["poles_per_s"]] == [0.0, 0.0]


def test_linear_base_pole_analysis_deterministic_order_for_unsorted_eigenvalues():
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    result = analyze_linear_base_poles(np.diag([2.0, -4.0, 0.5]))
    assert [pole["real"] for pole in result["poles_per_s"]] == [-4.0, 0.5, 2.0]

def test_analyze_nyquist_stability_accounts_for_clockwise_rhp_contour():
    from n2s.backend.pcb_frontend import analyze_nyquist_stability

    angles = np.linspace(0.0, -2.0 * np.pi, 257)
    unstable_contour = np.exp(1j * angles)
    unstable = analyze_nyquist_stability(
        unstable_contour,
        open_loop_rhp_pole_count=0,
        contour_complete=True,
    )
    assert unstable["winding_number_ccw_positive"] == -1
    assert unstable["closed_loop_rhp_zero_count"] == 1
    assert unstable["classification"] == "not_classified_unvalidated_evidence"
    assert unstable["stability_conclusion_provided"] is False

    stable_contour = 2.0 + 0.5 * np.exp(1j * angles)
    stable = analyze_nyquist_stability(
        stable_contour,
        open_loop_rhp_pole_count=0,
        contour_complete=True,
    )
    assert stable["winding_number_ccw_positive"] == 0
    assert stable["closed_loop_rhp_zero_count"] == 0
    assert stable["classification"] == "not_classified_unvalidated_evidence"
    assert stable["stability_conclusion_provided"] is False


def test_analyze_nyquist_stability_needs_complete_contour_attestation():
    from n2s.backend.pcb_frontend import analyze_nyquist_stability

    angles = np.linspace(0.0, -2.0 * np.pi, 257)
    result = analyze_nyquist_stability(
        2.0 + 0.5 * np.exp(1j * angles),
        open_loop_rhp_pole_count=0,
        contour_complete=False,
    )
    assert result["closed_loop_rhp_zero_count"] == 0
    assert result["classification"] == "not_classified_unvalidated_evidence"
    assert result["stability_conclusion_provided"] is False


@pytest.mark.parametrize(
    "pole_count",
    [-1, 1.5, True],
)
def test_analyze_nyquist_stability_rejects_invalid_open_loop_pole_count(pole_count):
    from n2s.backend.pcb_frontend import analyze_nyquist_stability

    contour = np.array([2+0j, 2+1j, 2+0j, 2-1j, 2+0j], dtype=np.complex128)
    with pytest.raises(ValueError, match="non-negative integer"):
        analyze_nyquist_stability(
            contour,
            open_loop_rhp_pole_count=pole_count,
            contour_complete=True,
        )


def test_analyze_nyquist_stability_rejects_inconsistent_argument_principle_counts():
    from n2s.backend.pcb_frontend import analyze_nyquist_stability

    angles = np.linspace(0.0, 2.0 * np.pi, 257)
    counterclockwise_contour = np.exp(1j * angles)
    with pytest.raises(ValueError, match="inconsistent"):
        analyze_nyquist_stability(
            counterclockwise_contour,
            open_loop_rhp_pole_count=0,
            contour_complete=True,
        )
