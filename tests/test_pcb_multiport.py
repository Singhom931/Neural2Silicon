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
    assert (tmp_path / "multiport" / "coupled_multiport_reference_report.json").is_file()


def test_generate_dc_restored_feedback_port_reference_has_matched_bias_and_excitations():
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks(
        reference_voltage_v=0.625,
        points_per_decade=10,
    )
    assert reference["schema"] == "n2s.dc-restored-coupled-feedback-reference/v1"
    assert len(reference["voltage_injection_decks"]) == 2
    assert reference["injection_contract"]["dc_source_value_v"] == 0.0
    assert reference["injection_contract"]["dc_restoration_resistor_per_port"] is True
    assert reference["injection_contract"]["restoration_reference_node"] == "REF"
    assert reference["injection_contract"]["reference_node_ac_grounded"] is True
    assert reference["injection_contract"]["dc_operating_point_preserved_by_source_pair"] is True
    for excited_port, deck in enumerate(reference["voltage_injection_decks"]):
        assert "VREF REF 0 DC 0.625" in deck
        assert deck.count(" DC 0 AC ") == 2
        assert sum(
            line.startswith("R_RESTORE_") for line in deck.splitlines()
        ) == 2
        assert all(
            line.split()[2] == "REF"
            for line in deck.splitlines()
            if line.startswith("R_RESTORE_")
        )
        for port in range(2):
            expected = 1 if port == excited_port else 0
            assert f"V_INJ_{port + 1} port_src_{port + 1} port_ret_{port + 1} DC 0 AC {expected}" in deck
        assert ".control" in deck and "\nop\n" in deck


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"matrix_gains": ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))}, "2x2"),
        ({"pole_frequencies_hz": ((1.0, 0.0), (1.0, 1.0))}, "positive finite"),
        ({"injection_resistance_ohm": 0.0}, "must be positive"),
    ],
)
def test_generate_dc_restored_feedback_port_reference_rejects_invalid_parameters(kwargs, message):
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
    )

    with pytest.raises(ValueError, match=message):
        generate_dc_restored_coupled_feedback_port_reference_decks(**kwargs)




@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_dc_restored_feedback_runner_fails_when_op_probe_is_missing(tmp_path, monkeypatch):
    from n2s.backend import pcb_frontend
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks(
        start_frequency_hz=10.0,
        stop_frequency_hz=1e5,
        points_per_decade=10,
    )
    original = pcb_frontend.run_ngspice
    calls = {"count": 0}

    def run_with_missing_probe(deck_path, output_dir):
        report = original(deck_path, output_dir)
        calls["count"] += 1
        if calls["count"] == 2:
            report = dict(report)
            report["output_voltages"] = dict(report["output_voltages"])
            report["output_voltages"].pop("ret_2")
        return report

    monkeypatch.setattr(pcb_frontend, "run_ngspice", run_with_missing_probe)
    with pytest.raises(RuntimeError, match="did not report every required DC operating-point probe"):
        run_dc_restored_coupled_feedback_port_reference_analysis(
            reference, tmp_path / "missing_probe"
        )
@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_dc_restored_coupled_feedback_ports_recover_reference_matrix(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_dc_restored_coupled_feedback_port_reference_decks,
        run_dc_restored_coupled_feedback_port_reference_analysis,
    )

    reference = generate_dc_restored_coupled_feedback_port_reference_decks(
        reference_voltage_v=0.625,
        start_frequency_hz=10.0,
        stop_frequency_hz=1e5,
        points_per_decade=10,
    )
    result = run_dc_restored_coupled_feedback_port_reference_analysis(
        reference, tmp_path / "dc_restored_feedback"
    )
    assert result["reference_match"] is True
    assert result["simulation_performed"] is True
    assert result["dimension"] == 2
    measured = (
        np.asarray(result["measured_matrix_real"], dtype=np.float64)
        + 1j * np.asarray(result["measured_matrix_imag"], dtype=np.float64)
    )
    assert measured.shape == (41, 2, 2)
    assert result["maximum_absolute_matrix_error"] < 2e-7
    assert len(result["excitation_runs"]) == 2
    assert all(item["zero_dc_injection_sources"] == 2 for item in result["dc_checks"])
    assert all(item["restoration_resistors"] == 2 for item in result["dc_checks"])
    assert result["operating_point_match"] is True
    assert result["operating_point_maximum_absolute_delta_v"] <= 2e-7
    assert set(result["operating_point_reference_v"]) == {
        "port_src_1", "port_src_2", "ret_1", "ret_2"
    }
    assert all("operating_point_v" in item for item in result["dc_checks"])
    assert (tmp_path / "dc_restored_feedback" / "dc_restored_feedback_port_reference_report.json").is_file()
