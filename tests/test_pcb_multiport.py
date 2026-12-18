undefined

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
    assert unstable["classification"] == "unstable"
    assert unstable["stability_conclusion_provided"] is True

    stable_contour = 2.0 + 0.5 * np.exp(1j * angles)
    stable = analyze_nyquist_stability(
        stable_contour,
        open_loop_rhp_pole_count=0,
        contour_complete=True,
    )
    assert stable["winding_number_ccw_positive"] == 0
    assert stable["closed_loop_rhp_zero_count"] == 0
    assert stable["classification"] == "asymptotically_stable"


def test_analyze_nyquist_stability_needs_complete_contour_attestation():
    from n2s.backend.pcb_frontend import analyze_nyquist_stability

    angles = np.linspace(0.0, -2.0 * np.pi, 257)
    result = analyze_nyquist_stability(
        2.0 + 0.5 * np.exp(1j * angles),
        open_loop_rhp_pole_count=0,
        contour_complete=False,
    )
    assert result["closed_loop_rhp_zero_count"] == 0
    assert result["classification"] == "not_classified_incomplete_contour"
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
