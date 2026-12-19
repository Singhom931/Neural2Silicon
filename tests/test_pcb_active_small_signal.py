import numpy as np
import pytest

from n2s.backend.pcb_active_small_signal import derive_active_rc_state_model_from_spice


def test_vccs_small_signal_extractor_builds_nodal_matrices_and_stable_pole():
    deck = """
* resistor, capacitor and a stabilizing VCCS
R1 n1 0 1k
C1 n1 0 1n
G1 n1 0 n1 0 0.5m
"""
    result = derive_active_rc_state_model_from_spice(deck)

    assert result["schema"] == "n2s.active-rc-vccs-state-model/v1"
    assert result["node_names"] == ["n1"]
    assert result["resistor_count"] == 1
    assert result["capacitor_count"] == 1
    assert result["vccs_count"] == 1
    np.testing.assert_allclose(result["conductance_matrix_siemens"], [[1.5e-3]])
    np.testing.assert_allclose(result["capacitance_matrix_farad"], [[1e-9]])
    np.testing.assert_allclose(result["state_matrix_per_s"], [[-1.5e6]])
    assert result["classification"] == "asymptotically_stable"
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert result["vendor_tia_model_supported"] is False


def test_vccs_small_signal_extractor_detects_active_unstable_pole():
    deck = "R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 -2m\n"
    result = derive_active_rc_state_model_from_spice(deck)

    np.testing.assert_allclose(result["conductance_matrix_siemens"], [[-1e-3]])
    np.testing.assert_allclose(result["state_matrix_per_s"], [[1e6]])
    assert result["classification"] == "unstable"
    assert result["maximum_pole_real_part_per_s"] == pytest.approx(1e6)


def test_vccs_small_signal_extractor_preserves_nonsymmetric_coupling():
    deck = """
R1 n1 0 1k
R2 n2 0 2k
C1 n1 0 1n
C2 n2 0 2n
G12 n1 0 n2 0 0.25m
"""
    result = derive_active_rc_state_model_from_spice(deck)
    conductance = np.asarray(result["conductance_matrix_siemens"])

    assert result["node_names"] == ["n1", "n2"]
    assert conductance[0, 1] == pytest.approx(0.25e-3)
    assert conductance[1, 0] == pytest.approx(0.0)
    assert not np.allclose(conductance, conductance.T)
    assert result["state_matrix_per_s"] != np.zeros((2, 2)).tolist()


@pytest.mark.parametrize(
    ("deck", "message"),
    [
        ("R1 n1 0 1k\nC1 n1 0 1n\nE1 n1 0 n1 0 2\n", "only four-token R/C and six-token G"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 nan\n", "unsupported numeric value"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 inf\n", "unsupported numeric value"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nR1 n1 0 2k\n", "Duplicate element"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 1x\n", "unsupported value suffix"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 1m\n.control\n", "directive"),
    ],
)
def test_vccs_small_signal_extractor_rejects_unsupported_or_malformed_decks(deck, message):
    with pytest.raises(ValueError, match=message):
        derive_active_rc_state_model_from_spice(deck)


def test_vccs_small_signal_extractor_rejects_floating_control_node():
    deck = "R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 ctrl 0 1m\nC2 ctrl 0 1n\n"
    with pytest.raises(ValueError, match="DC resistive path"):
        derive_active_rc_state_model_from_spice(deck)


def test_vccs_small_signal_extractor_rejects_singular_capacitance_matrix():
    deck = "R1 n1 0 1k\nR2 n2 0 1k\nC1 n1 n2 1n\n"
    with pytest.raises(ValueError, match="Capacitance matrix must be positive definite"):
        derive_active_rc_state_model_from_spice(deck)


def test_vccs_small_signal_extractor_honors_explicit_node_order():
    deck = "R1 n1 0 1k\nR2 n2 0 2k\nC1 n1 0 1n\nC2 n2 0 2n\nG1 n1 0 n2 0 0.5m\n"
    normal = derive_active_rc_state_model_from_spice(deck)
    reverse = derive_active_rc_state_model_from_spice(deck, node_names=("n2", "n1"))
    permutation = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(
        reverse["conductance_matrix_siemens"],
        permutation @ np.asarray(normal["conductance_matrix_siemens"]) @ permutation,
    )
    np.testing.assert_allclose(
        reverse["capacitance_matrix_farad"],
        permutation @ np.asarray(normal["capacitance_matrix_farad"]) @ permutation,
    )
