import hashlib
import shutil
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_network import build_bus_resistance_network
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.spice import run_ngspice
from n2s.backend.pcb_vendor_network import (
    generate_vendor_opamp_distributed_copper_tia_deck,
)


@pytest.fixture
def prototype():
    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    return design, routes, network


def test_vendor_tia_deck_connects_each_polarity_to_distributed_copper(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )

    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, [0.5, -0.25, 0.75, 1.0],
        str(model), "TESTAMP",
    )

    assert report["schema"] == "n2s.vendor-opamp-distributed-copper-tia/v1"
    assert report["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert report["model_size_bytes"] == model.stat().st_size
    assert report["matrix_resistor_count"] == 32
    assert report["bus_trace_resistor_count"] == 113
    assert report["via_barrel_resistor_count"] == 64
    assert report["vendor_tia_channel_count"] == 8
    assert report["input_driver_resistor_count"] == 4
    assert report["analyses"] == [
        "operating_point", "closed_loop_ac_1hz_to_100mhz", "transient_pulse"
    ]
    assert f'.include "{model.resolve().as_posix()}"' in deck
    assert "R_DRV_0 SRC_0 " in deck
    assert "RVIA_" in deck and "RBUS_" in deck
    assert "XU_P_0 0 " in deck and "XU_N_3 0 " in deck
    assert "R_FB_P_0 " in deck and "C_FB_N_3 " in deck
    assert "B_DIFF_0 OUT_DIFF_0 0" in deck
    assert "ac dec 100 1 100Meg" in deck
    assert "vendor_network_ac_response_3.csv" in deck
    assert "vendor_network_transient_response_3.csv" in deck
    assert report["simulation_performed"] is False
    assert "phase margin" in " ".join(report["limitations"])



def test_vendor_tia_deck_scales_copper_resistance_for_temperature_corner(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "vendor_temperature.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    reference_c = float(network["stackup_assumption"]["temperature_c"])
    hot_c = reference_c + 40.0
    nominal_deck, nominal_report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    hot_deck, hot_report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP", temperature_c=hot_c
    )
    expected_factor = 1.0 + 0.00393 * 40.0
    assert nominal_report["parameters"]["copper_temperature_factor"] == pytest.approx(1.0)
    assert hot_report["parameters"]["copper_temperature_factor"] == pytest.approx(expected_factor)
    assert f".temp {hot_c:.12g}" in hot_deck
    def resistor_value(deck, reference):
        line = next(line for line in deck.splitlines() if line.split() and line.split()[0] == reference)
        return float(line.split()[-1])

    for element in network["elements"]:
        reference = element["reference"]
        assert resistor_value(nominal_deck, reference) == pytest.approx(element["resistance_ohm"])
        assert resistor_value(hot_deck, reference) == pytest.approx(element["resistance_ohm"] * expected_factor)
    for row in range(int(design["matrix_shape"][0])):
        for col in range(int(design["matrix_shape"][1])):
            for polarity in ("P", "N"):
                reference = f"R_{polarity}_{row}_{col}"
                assert resistor_value(hot_deck, reference) == pytest.approx(
                    resistor_value(nominal_deck, reference) * expected_factor
                )
    assert nominal_deck != hot_deck

def test_vendor_tia_deck_respects_explicit_nondefault_pin_order(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP out vminus inn vplus inp\n.ends TESTAMP\n", encoding="utf-8")
    deck, _ = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP",
        instance_pin_order=("out", "vminus", "inn", "vplus", "inp"),
    )
    assert "XU_P_0 OUT_P_0 VEE " in deck
    assert "OUT_P_0 VEE " in deck


def test_vendor_tia_deck_rejects_missing_model(tmp_path, prototype):
    design, routes, network = prototype
    with pytest.raises(FileNotFoundError, match="model not found"):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, network, routes, np.ones(4),
            str(tmp_path / "missing.lib"), "TESTAMP",
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"supply_negative_v": 0.0}, "must be negative"),
        ({"feedback_resistance_ohm": 0.0}, "must be positive"),
        ({"input_driver_resistance_ohm": -1.0}, "cannot be negative"),
        ({"transient_period_s": 1e-6}, "must fit within its period"),
        ({"copper_tempco_per_c": -0.001}, "cannot be negative"),
        ({"temperature_c": float("nan")}, "temperature_c must be finite"),
    ],
)
def test_vendor_tia_deck_rejects_invalid_parameters(tmp_path, prototype, kwargs, message):
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, network, routes, np.ones(4), str(model), "TESTAMP", **kwargs
        )


def test_vendor_tia_deck_rejects_duplicate_matrix_cell(tmp_path, prototype):
    design, routes, network = prototype
    malformed = dict(design)
    malformed["cells"] = list(design["cells"]) + [dict(design["cells"][0])]
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or duplicate matrix cells"):
        generate_vendor_opamp_distributed_copper_tia_deck(
            malformed, network, routes, np.ones(4), str(model), "TESTAMP"
        )


def test_vendor_tia_deck_rejects_duplicate_bus_trunk(tmp_path, prototype):
    design, routes, network = prototype
    malformed = dict(network)
    malformed["elements"] = list(network["elements"])
    trunk = next(element for element in network["elements"] if element.get("role") == "trunk")
    malformed["elements"].append(dict(trunk))
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate trunk elements"):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, malformed, routes, np.ones(4), str(model), "TESTAMP"
        )


def test_vendor_tia_deck_rejects_missing_endpoint_via(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    malformed = dict(network)
    malformed["elements"] = [
        element for element in network["elements"]
        if not (element["kind"] == "via_barrel_segment" and element["node_a"] == "PAD:R0_C0_P_IN")
    ]
    with pytest.raises(ValueError, match="every matrix endpoint pad exactly once"):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, malformed, routes, np.ones(4), str(model), "TESTAMP"
        )



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_vendor_tia_deck_executes_with_synthetic_amplifier(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "synthetic_opamp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, [0.5, -0.25, 0.75, 1.0],
        str(model), "TESTAMP",
    )
    deck_path = tmp_path / "vendor_network.cir"
    deck_path.write_text(deck, encoding="utf-8")

    simulation = run_ngspice(deck_path, tmp_path)

    assert simulation["simulation_performed"] is True
    assert simulation["all_output_voltages_parsed"] is True
    assert set(simulation["output_voltages"]) == set(report["output_nodes"])
    for filename in report["outputs"]["ac"] + report["outputs"]["transient"]:
        output = tmp_path / filename
        assert output.is_file()
        assert output.stat().st_size > 0
    log = (tmp_path / "ngspice.log").read_text(encoding="utf-8")
    assert "No. of Data Rows" in log


@pytest.mark.parametrize(
    ("subcircuit_name", "model_text", "message"),
    [
        ("9TESTAMP", ".subckt 9TESTAMP a b c d e\n.ends 9TESTAMP\n", "simple SPICE identifier"),
        ("TESTAMP", ".subckt OTHER a b c d e\n.ends OTHER\n", "declare subcircuit"),
        ("TESTAMP", ".subckt TESTAMP a b c d\n.ends TESTAMP\n", "exactly five"),
        ("TESTAMP", ".subckt TESTAMP a b c d e\n.subckt testamp a b c d e\n.ends testamp\n", "exactly once"),
    ],
)
def test_vendor_tia_deck_rejects_invalid_subcircuit_declaration(
    tmp_path, prototype, subcircuit_name, model_text, message
):
    design, routes, network = prototype
    model = tmp_path / "invalid_vendor.lib"
    model.write_text(model_text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, network, routes, np.ones(4), str(model), subcircuit_name
        )


def test_vendor_tia_deck_accepts_continued_subcircuit_pin_declaration(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "continued_vendor.lib"
    model.write_text(
        "* model header\n"
        ".subckt TESTAMP inp inn $ first signal pins\n"
        "+ vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    assert "XU_P_0 0 " in deck
    assert report["vendor_tia_channel_count"] == 8


def test_vendor_tia_deck_rejects_duplicate_declared_pins(tmp_path, prototype):
    design, routes, network = prototype
    model = tmp_path / "duplicate_pins.lib"
    model.write_text(
        ".subckt TESTAMP inp inp vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="five distinct pins"):
        generate_vendor_opamp_distributed_copper_tia_deck(
            design, network, routes, np.ones(4), str(model), "TESTAMP"
        )


def test_vendor_tia_corner_decks_generate_independent_parameter_cases(tmp_path, prototype):
    from n2s.backend.pcb_vendor_network import generate_vendor_tia_corner_decks
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    result = generate_vendor_tia_corner_decks(
        design, network, routes, np.ones(4), str(model), "TESTAMP",
        [
            {"name": "nominal", "overrides": {}},
            {"name": "low_gain", "overrides": {"feedback_resistance_ohm": 80.0, "feedback_capacitance_f": 1.5e-12}},
            {"name": "heavy_load", "overrides": {"output_load_resistance_ohm": 5e3, "differential_load_resistance_ohm": 5e3}},
            {"name": "hot", "overrides": {"temperature_c": 80.0}},
        ], base_parameters={"supply_positive_v": 2.0, "supply_negative_v": -2.0},
    )
    assert result["schema"] == "n2s.vendor-tia-parameter-corners/v1"
    assert result["corner_count"] == 4 and result["simulation_performed"] is False
    by_name = {item["name"]: item for item in result["corners"]}
    assert by_name["nominal"]["parameters"]["supply_positive_v"] == 2.0
    assert by_name["low_gain"]["parameters"]["feedback_resistance_ohm"] == 80.0
    assert by_name["heavy_load"]["parameters"]["output_load_resistance_ohm"] == 5e3
    hot = by_name["hot"]
    assert hot["parameters"]["temperature_c"] == 80.0
    assert hot["parameters"]["copper_temperature_factor"] > 1.0
    assert ".temp 80" in hot["deck"]
    assert hot["deck"] != by_name["nominal"]["deck"]
    assert by_name["nominal"]["deck"] != by_name["low_gain"]["deck"]


@pytest.mark.parametrize(("cases", "base", "message"), [
    ([], None, "non-empty"),
    ([{"name": "bad name", "overrides": {}}], None, "simple unique name"),
    ([{"name": "same"}, {"name": "same"}], None, "Duplicate corner"),
    ([{"name": "unknown", "overrides": {"not_a_supported_temperature": 80.0}}], None, "unsupported parameters"),
    ([{"name": "ok", "overrides": {"not_a_parameter": 1.0}}], None, "unsupported parameters"),
    ([{"name": "ok"}], {"model_file": "override.lib"}, "Unsupported base"),
])
def test_vendor_tia_corner_decks_reject_invalid_corner_definitions(tmp_path, prototype, cases, base, message):
    from n2s.backend.pcb_vendor_network import generate_vendor_tia_corner_decks
    design, routes, network = prototype
    model = tmp_path / "vendor.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        generate_vendor_tia_corner_decks(design, network, routes, np.ones(4), str(model), "TESTAMP", cases, base_parameters=base)



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_vendor_tia_corner_decks_execute_in_isolated_directories(tmp_path, prototype):
    from n2s.backend.pcb_vendor_network import (
        generate_vendor_tia_corner_decks, simulate_vendor_tia_corner_decks,
    )
    design, routes, network = prototype
    model = tmp_path / "synthetic_opamp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n", encoding="utf-8",
    )
    generated = generate_vendor_tia_corner_decks(
        design, network, routes, np.ones(4), str(model), "TESTAMP",
        [{"name": "nominal"}, {"name": "loaded", "overrides": {"output_load_resistance_ohm": 5e3}}],
    )
    result = simulate_vendor_tia_corner_decks(generated, tmp_path / "runs")
    assert result["schema"] == "n2s.vendor-tia-corner-simulation/v1"
    assert result["corner_count"] == 2 and result["simulation_performed"] is True
    for corner in result["results"]:
        assert corner["simulation"]["exit_code"] == 0
        assert corner["simulation"]["all_output_voltages_parsed"] is True
        assert len(corner["artifacts"]) == 8
        assert all(item["size_bytes"] > 0 for item in corner["artifacts"])
    assert (tmp_path / "runs" / "nominal" / "ngspice.log").is_file()
    assert (tmp_path / "runs" / "loaded" / "ngspice.log").is_file()


def test_normalized_determinant_function_combines_sequential_return_ratios():
    from n2s.backend.pcb_frontend import calculate_normalized_determinant_function

    frequency = np.logspace(1, 5, 17)
    s = 2j * np.pi * frequency
    rr_first = 2.0 / (1.0 + s / 1e3)
    rr_second = -0.2 / (1.0 + s / 2e4)
    result = calculate_normalized_determinant_function(
        frequency,
        {"input_feedback": rr_first, "output_feedback": rr_second},
    )
    ndf = np.asarray(result["normalized_determinant_real"]) + 1j * np.asarray(
        result["normalized_determinant_imag"]
    )
    total = np.asarray(result["total_return_ratio_real"]) + 1j * np.asarray(
        result["total_return_ratio_imag"]
    )
    np.testing.assert_allclose(ndf, (1.0 + rr_first) * (1.0 + rr_second))
    np.testing.assert_allclose(total, ndf - 1.0)
    assert result["loop_elimination_order"] == ["input_feedback", "output_feedback"]
    assert result["simulation_performed"] is False
    assert "earlier loops are neutralized" in result["measurement_scope"]


@pytest.mark.parametrize(
    ("frequency", "loops", "message"),
    [
        ([10.0], {"loop": [0.1]}, "at least two"),
        ([10.0, 10.0], {"loop": [0.1, 0.2]}, "strictly increasing"),
        ([10.0, 100.0], {}, "non-empty"),
        ([10.0, 100.0], {"loop": [0.1]}, "match the frequency"),
        ([10.0, 100.0], {"loop": [0.1, complex(float("nan"), 0.0)]}, "finite"),
    ],
)
def test_normalized_determinant_function_rejects_invalid_inputs(
    frequency, loops, message
):
    from n2s.backend.pcb_frontend import calculate_normalized_determinant_function

    with pytest.raises(ValueError, match=message):
        calculate_normalized_determinant_function(
            np.asarray(frequency, dtype=np.float64), loops
        )



def test_count_nyquist_encirclements_reports_orientation_and_multiple_turns():
    from n2s.backend.pcb_frontend import count_nyquist_encirclements

    theta = np.linspace(0.0, 2.0 * np.pi, 257)
    ccw = 2.0 * np.exp(1j * theta)
    cw = 2.0 * np.exp(-1j * theta)
    twice = 2.0 * np.exp(2j * theta)
    assert count_nyquist_encirclements(ccw)["winding_number_ccw_positive"] == 1
    assert count_nyquist_encirclements(cw)["winding_number_ccw_positive"] == -1
    assert count_nyquist_encirclements(twice)["counterclockwise_encirclements"] == 2
    assert count_nyquist_encirclements(ccw + 3.0)["winding_number_ccw_positive"] == 0


@pytest.mark.parametrize(
    ("contour", "message"),
    [
        ([1 + 0j, 1 + 1j, -1 + 1j, -1 + 0j], "explicitly closed"),
        ([1 + 0j, 1 + 1j, 0 + 0j, 1 + 0j], "touches or approaches the origin"),
        ([1 + 0j, 1 + 1j, -1 - 1j, 1 + 0j], "segment touches or approaches the origin"),
        ([1 + 0j, complex(float("nan"), 0), 1 + 0j, 1 + 0j], "finite"),
    ],
)
def test_count_nyquist_encirclements_rejects_invalid_contours(contour, message):
    from n2s.backend.pcb_frontend import count_nyquist_encirclements

    with pytest.raises(ValueError, match=message):
        count_nyquist_encirclements(np.asarray(contour, dtype=np.complex128))


def test_count_nyquist_encirclements_rejects_invalid_origin_tolerance():
    from n2s.backend.pcb_frontend import count_nyquist_encirclements

    contour = np.array([1 + 0j, 1 + 1j, -1 + 1j, -1 + 0j, 1 + 0j])
    with pytest.raises(ValueError, match="origin_tolerance"):
        count_nyquist_encirclements(contour, origin_tolerance=0.0)


def test_tian_return_ratio_recovers_known_stable_and_unstable_reference_loops():
    from n2s.backend.pcb_frontend import tian_return_ratio_from_measurements

    frequency = np.logspace(0, 7, 401)
    s = 2j * np.pi * frequency
    # For 1 + T(s) = 0, positive K gives a stable second-order
    # characteristic polynomial; K < -1 gives one right-half-plane pole.
    for gain, expected_stable in ((10.0, True), (-10.0, False)):
        p1, p2 = 1e3, 1e4
        expected = gain / ((1.0 + s / p1) * (1.0 + s / p2))
        # Build non-zero synthetic A/B/C/D phasors, solving for A so
        # the Tian equation returns the known reference return ratio.
        b = np.full(expected.shape, 0.03 + 0.02j, dtype=np.complex128)
        c = np.full(expected.shape, 0.4 - 0.1j, dtype=np.complex128)
        d = np.full(expected.shape, 0.2 + 0.05j, dtype=np.complex128)
        u = expected / (1.0 + expected)
        a = (u + 2.0 * b * c - d) / (2.0 * d - 1.0)
        recovered = tian_return_ratio_from_measurements(
            frequency,
            -b,       # B = -I(Vi1), voltage-injection run
            d,        # D = V(X1), voltage-injection run
            -a,       # A = -I(Vi2), current-injection run
            c,        # C = V(X2), current-injection run
        )
        np.testing.assert_allclose(recovered, expected, rtol=2e-12, atol=2e-12)
        # Independent characteristic-polynomial check for the reference model.
        roots = np.roots([1.0, p1 + p2, p1 * p2 * (1.0 + gain)])
        assert bool(np.all(np.real(roots) < 0.0)) is expected_stable


def test_tian_return_ratio_rejects_singular_measurement_combination():
    from n2s.backend.pcb_frontend import tian_return_ratio_from_measurements

    frequency = np.array([10.0, 100.0, 1000.0])
    zeros = np.zeros(3, dtype=np.complex128)
    # A=0, B=C=0, D=1 makes the Tian denominator exactly zero.
    with pytest.raises(ValueError, match="singular"):
        tian_return_ratio_from_measurements(
            frequency, zeros, np.ones(3, dtype=np.complex128),
            zeros, zeros,
        )


def test_parse_ngspice_complex_ac_wrdata_reads_multiple_phasors(tmp_path):
    from n2s.backend.pcb_frontend import parse_ngspice_complex_ac_wrdata

    data = tmp_path / "tian_measurements.dat"
    data.write_text(
        "* frequency, then real/imaginary pairs\n"
        "1  1.0  0.5  -2.0  0.25\n"
        "10 0.5 -0.25 3.0 -1.5\n"
        "100 0.0 1.0 4.0 2.0\n",
        encoding="utf-8",
    )
    parsed = parse_ngspice_complex_ac_wrdata(
        data, vector_names=("i_voltage", "v_current")
    )
    assert parsed["schema"] == "n2s.ngspice-complex-ac-data/v1"
    np.testing.assert_array_equal(parsed["frequency_hz"], [1.0, 10.0, 100.0])
    np.testing.assert_array_equal(
        parsed["phasors"]["i_voltage"], [1.0 + 0.5j, 0.5 - 0.25j, 1.0j]
    )
    np.testing.assert_array_equal(
        parsed["phasors"]["v_current"], [-2.0 + 0.25j, 3.0 - 1.5j, 4.0 + 2.0j]
    )


@pytest.mark.parametrize(
    ("contents", "names", "message"),
    [
        ("1 1 0 2\n10 2 0 3\n", ("a",), "exactly 3 columns"),
        ("1 1 0\n1 2 0\n", ("a",), "strictly increasing"),
        ("0 1 0\n10 2 0\n", ("a",), "positive"),
        ("1 1 nan\n10 2 0\n", ("a",), "NaN or infinite"),
        ("1 1 0 2 0\n10 2 0 3 0\n", ("a", "a"), "unique"),
    ],
)
def test_parse_ngspice_complex_ac_wrdata_rejects_invalid_tables(
    tmp_path, contents, names, message
):
    from n2s.backend.pcb_frontend import parse_ngspice_complex_ac_wrdata

    data = tmp_path / "invalid_ac.dat"
    data.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        parse_ngspice_complex_ac_wrdata(data, vector_names=names)


def test_parse_ngspice_complex_ac_wrdata_rejects_missing_file(tmp_path):
    from n2s.backend.pcb_frontend import parse_ngspice_complex_ac_wrdata

    with pytest.raises(FileNotFoundError, match="does not exist"):
        parse_ngspice_complex_ac_wrdata(
            tmp_path / "missing.dat", vector_names=("voltage",)
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
@pytest.mark.parametrize("gain", [10.0, -10.0])
def test_ngspice_tian_dual_injection_recovers_two_pole_reference(tmp_path, gain):
    from n2s.backend.pcb_frontend import (
        generate_tian_reference_decks,
        run_tian_dual_injection_analysis,
    )

    reference = generate_tian_reference_decks(
        open_loop_gain=gain,
        first_pole_hz=1e3,
        second_pole_hz=1e4,
        start_frequency_hz=10.0,
        stop_frequency_hz=1e7,
        points_per_decade=50,
    )
    voltage_deck = tmp_path / "voltage_reference.cir"
    current_deck = tmp_path / "current_reference.cir"
    voltage_deck.write_text(reference["voltage_injection_deck"], encoding="utf-8")
    current_deck.write_text(reference["current_injection_deck"], encoding="utf-8")

    result = run_tian_dual_injection_analysis(
        voltage_deck, current_deck, tmp_path / "tian_analysis"
    )
    frequency = np.asarray(result["frequency_hz"], dtype=np.float64)
    measured = (
        np.asarray(result["return_ratio_real"], dtype=np.float64)
        + 1j * np.asarray(result["return_ratio_imag"], dtype=np.float64)
    )
    s = 2j * np.pi * frequency
    expected = gain / (
        (1.0 + s / (2.0 * np.pi * 1e3))
        * (1.0 + s / (2.0 * np.pi * 1e4))
    )
    np.testing.assert_allclose(measured, expected, rtol=2e-4, atol=2e-7)
    assert result["measurement_mapping"]["A"] == "-I(Vi2) from current-injection run"
    assert result["measurement_mapping"]["B"] == "-I(Vi1) from voltage-injection run"
    assert result["measurement_mapping"]["C"] == "V(X2) from current-injection run"
    assert result["measurement_mapping"]["D"] == "V(X1) from voltage-injection run"
    assert result["input_decks"]["voltage_injection"]["sha256"]
    assert result["input_decks"]["current_injection"]["sha256"]


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_wrdata_complex_ac_parser_with_real_simulation(tmp_path):
    from n2s.backend.pcb_frontend import parse_ngspice_complex_ac_wrdata

    deck = tmp_path / "rc_ac.cir"
    data = tmp_path / "rc_ac.dat"
    deck.write_text(
        "* RC low-pass AC phasor export fixture\n"
        "VIN in 0 AC 1\n"
        "R1 in out 1k\n"
        "C1 out 0 1u\n"
        ".control\n"
        "set noaskquit\n"
        "set wr_singlescale\n"
        "ac dec 10 1 1Meg\n"
        f"wrdata {data.as_posix()} v(out) i(VIN)\n"
        "quit\n"
        ".endc\n"
        ".end\n",
        encoding="utf-8",
    )
    simulation = run_ngspice(deck, tmp_path)
    assert simulation["exit_code"] == 0
    assert data.is_file() and data.stat().st_size > 0
    parsed = parse_ngspice_complex_ac_wrdata(
        data, vector_names=("v_out", "i_vin")
    )
    frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
    voltage = np.asarray(parsed["phasors"]["v_out"], dtype=np.complex128)
    current = np.asarray(parsed["phasors"]["i_vin"], dtype=np.complex128)
    assert frequency.size > 20
    assert np.all(np.isfinite(voltage.real)) and np.all(np.isfinite(voltage.imag))
    assert np.all(np.isfinite(current.real)) and np.all(np.isfinite(current.imag))
    # Compare every complex sample against the analytical RC response. This
    # checks both magnitude/phase parsing and ngspice's voltage-source current
    # orientation, rather than merely checking qualitative trends.
    expected_voltage = 1.0 / (1.0 + 1j * 2.0 * np.pi * frequency * 1e-3)
    expected_source_current = -(1.0 - expected_voltage) / 1e3
    np.testing.assert_allclose(voltage, expected_voltage, rtol=2e-5, atol=1e-9)
    np.testing.assert_allclose(current, expected_source_current, rtol=2e-5, atol=1e-9)


def test_run_tian_dual_injection_analysis_pairs_runs_and_recovers_ratio(tmp_path, monkeypatch):
    from n2s.backend import spice
    from n2s.backend.pcb_frontend import run_tian_dual_injection_analysis

    frequency = np.logspace(0, 5, 31)
    s = 2j * np.pi * frequency
    expected = 8.0 / ((1.0 + s / 1e3) * (1.0 + s / 1e4))
    b = np.full(expected.shape, 0.03 + 0.02j, dtype=np.complex128)
    c = np.full(expected.shape, 0.4 - 0.1j, dtype=np.complex128)
    d = np.full(expected.shape, 0.2 + 0.05j, dtype=np.complex128)
    u = expected / (1.0 + expected)
    a = (u + 2.0 * b * c - d) / (2.0 * d - 1.0)

    def write_table(path, first, second):
        rows = ["* frequency, real/imaginary vector pairs"]
        for f, x, y in zip(frequency, first, second):
            rows.append(f"{f:.16g} {x.real:.16g} {x.imag:.16g} {y.real:.16g} {y.imag:.16g}")
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def fake_run(deck_path, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        if Path(deck_path).name == "voltage.cir":
            write_table(output_dir / "voltage_injection_ac.dat", -b, d)
        else:
            write_table(output_dir / "current_injection_ac.dat", -a, c)
        return {"exit_code": 0, "simulation_performed": True, "deck": str(deck_path)}

    monkeypatch.setattr(spice, "run_ngspice", fake_run)
    voltage_deck = tmp_path / "voltage.cir"
    current_deck = tmp_path / "current.cir"
    voltage_deck.write_text("* voltage run\n", encoding="utf-8")
    current_deck.write_text("* current run\n", encoding="utf-8")

    result = run_tian_dual_injection_analysis(
        voltage_deck, current_deck, tmp_path / "analysis"
    )

    assert result["schema"] == "n2s.tian-dual-injection-analysis/v1"
    np.testing.assert_allclose(
        np.asarray(result["return_ratio_real"]) + 1j * np.asarray(result["return_ratio_imag"]),
        expected,
        rtol=2e-12,
        atol=2e-12,
    )
    assert result["measurement_mapping"]["A"] == "-I(Vi2) from current-injection run"
    assert result["input_decks"]["voltage_injection"]["sha256"] == hashlib.sha256(
        voltage_deck.read_bytes()
    ).hexdigest()
    assert result["input_decks"]["current_injection"]["size_bytes"] == current_deck.stat().st_size
    assert (tmp_path / "analysis" / "tian_loop_gain_report.json").is_file()


def test_run_tian_dual_injection_analysis_rejects_mismatched_frequency_grids(tmp_path, monkeypatch):
    from n2s.backend import spice
    from n2s.backend.pcb_frontend import run_tian_dual_injection_analysis

    def fake_run(deck_path, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        frequencies = [1.0, 10.0, 100.0] if Path(deck_path).name == "voltage.cir" else [1.0, 11.0, 100.0]
        filename = "voltage_injection_ac.dat" if Path(deck_path).name == "voltage.cir" else "current_injection_ac.dat"
        (output_dir / filename).write_text(
            "\n".join(f"{f} 0.1 0.0 0.2 0.0" for f in frequencies) + "\n",
            encoding="utf-8",
        )
        return {"exit_code": 0}

    monkeypatch.setattr(spice, "run_ngspice", fake_run)
    voltage_deck = tmp_path / "voltage.cir"
    current_deck = tmp_path / "current.cir"
    voltage_deck.write_text("* voltage\n", encoding="utf-8")
    current_deck.write_text("* current\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frequency grids must match"):
        run_tian_dual_injection_analysis(
            voltage_deck, current_deck, tmp_path / "analysis"
        )



def test_run_tian_dual_injection_analysis_rejects_empty_vector_names(tmp_path):
    from n2s.backend.pcb_frontend import run_tian_dual_injection_analysis

    voltage_deck = tmp_path / "voltage.cir"
    current_deck = tmp_path / "current.cir"
    voltage_deck.write_text("* voltage\n", encoding="utf-8")
    current_deck.write_text("* current\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty strings"):
        run_tian_dual_injection_analysis(
            voltage_deck,
            current_deck,
            tmp_path / "analysis",
            voltage_vector_names=("", "v_x1"),
        )



def test_sequential_tian_source_audit_requires_matching_voltage_current_loop_ids(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    common = "R1 in out 1k\n"
    voltage.write_text(
        common
        + "V_INJ_LOOP_A in 0 DC 0 AC 1\n"
        + "I_INJ_LOOP_B out 0 DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        common
        + "V_INJ_LOOP_A in 0 DC 0 AC 0\n"
        + "I_INJ_LOOP_B out 0 DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must form one named loop pair"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_a",
            voltage_source_ref="V_INJ_LOOP_A",
            current_source_ref="I_INJ_LOOP_B",
            neutralized_source_refs=[],
        )


def test_sequential_tian_source_audit_rejects_declared_source_not_nulled_in_both_decks(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "R1 in out 1k\n"
        "V_INJ_A in 0 DC 0 AC 1\n"
        "I_INJ_A out 0 DC 0 AC 0\n"
        "V_INJ_B in 0 DC 0 AC 1\n"
        "I_INJ_B out 0 DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "R1 in out 1k\n"
        "V_INJ_A in 0 DC 0 AC 0\n"
        "I_INJ_A out 0 DC 0 AC 0\n"
        "V_INJ_B in 0 DC 0 AC 0\n"
        "I_INJ_B out 0 DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Previously neutralized voltage source V_INJ_A"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_b",
            voltage_source_ref="V_INJ_B",
            current_source_ref="I_INJ_B",
            neutralized_source_refs=["V_INJ_A"],
        )


def test_sequential_tian_source_audit_rejects_duplicate_neutralized_refs(tmp_path):
    from n2s.backend.pcb_frontend import _audit_sequential_tian_deck_pair

    voltage = tmp_path / "voltage.cir"
    current = tmp_path / "current.cir"
    voltage.write_text(
        "R1 in out 1k\n"
        "V_INJ_A in 0 DC 0 AC 1\n"
        "I_INJ_A out 0 DC 0 AC 0\n",
        encoding="utf-8",
    )
    current.write_text(
        "R1 in out 1k\n"
        "V_INJ_A in 0 DC 0 AC 0\n"
        "I_INJ_A out 0 DC 0 AC 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be unique"):
        _audit_sequential_tian_deck_pair(
            voltage, current,
            loop_name="loop_a",
            voltage_source_ref="V_INJ_A",
            current_source_ref="I_INJ_A",
            neutralized_source_refs=["V_INJ_OLD", "V_INJ_OLD"],
        )


def test_run_sequential_multi_loop_tian_analysis_orders_and_composes_runs(tmp_path, monkeypatch):
    from n2s.backend import pcb_frontend

    frequency = np.array([10.0, 100.0, 1000.0])
    calls = []

    def fake_run(voltage_path, current_path, output_dir, **kwargs):
        calls.append((Path(voltage_path).name, Path(current_path).name, Path(output_dir).name))
        ratio = np.array([0.1 + 0.2j, 0.2 + 0.1j, 0.3 + 0.0j])
        if Path(voltage_path).stem.startswith("second"):
            ratio = np.array([0.4 + 0.1j, 0.1 + 0.3j, 0.2 + 0.2j])
        return {
            "frequency_hz": frequency.tolist(),
            "return_ratio_real": ratio.real.tolist(),
            "return_ratio_imag": ratio.imag.tolist(),
        }

    monkeypatch.setattr(pcb_frontend, "run_tian_dual_injection_analysis", fake_run)
    experiments = [
        {
            "loop_name": "input_bus",
            "voltage_injection_deck_path": "first_voltage.cir",
            "current_injection_deck_path": "first_current.cir",
            "neutralized_loops": [],
        },
        {
            "loop_name": "feedback",
            "voltage_injection_deck_path": "second_voltage.cir",
            "current_injection_deck_path": "second_current.cir",
            "neutralized_loops": ["input_bus"],
        },
    ]

    report = pcb_frontend.run_sequential_multi_loop_tian_analysis(
        experiments, tmp_path / "sequential"
    )

    assert all("_source_audit" not in experiment for experiment in experiments)

    assert report["schema"] == "n2s.sequential-multi-loop-tian-analysis/v1"
    assert report["loop_elimination_order"] == ["input_bus", "feedback"]
    assert calls == [
        ("first_voltage.cir", "first_current.cir", "loop_001"),
        ("second_voltage.cir", "second_current.cir", "loop_002"),
    ]
    assert report["all_loops_nulled_base_stability"] == "not_verified"
    assert report["loop_experiments"][1]["neutralized_loops_before_measurement"] == ["input_bus"]
    assert (tmp_path / "sequential" / "sequential_multi_loop_tian_report.json").is_file()



def _write_sequential_tian_deck_pair(tmp_path, prefix, loop_ids, target_loop):
    """Write a structurally paired voltage/current deck from a loop inventory."""
    common = "R1 in out 1k\n"
    voltage_lines = [common]
    current_lines = [common]
    for loop_id in loop_ids:
        voltage_ref = f"V_INJ_{loop_id}".upper()
        current_ref = f"I_INJ_{loop_id}".upper()
        voltage_ac = 1.0 if loop_id == target_loop else 0.0
        current_ac = 1.0 if loop_id == target_loop else 0.0
        voltage_lines.append(
            f"{voltage_ref} in 0 DC 0 AC {voltage_ac:g}\n"
        )
        voltage_lines.append(
            f"{current_ref} out 0 DC 0 AC 0\n"
        )
        current_lines.append(
            f"{voltage_ref} in 0 DC 0 AC 0\n"
        )
        current_lines.append(
            f"{current_ref} out 0 DC 0 AC {current_ac:g}\n"
        )
    voltage_path = tmp_path / f"{prefix}_voltage.cir"
    current_path = tmp_path / f"{prefix}_current.cir"
    voltage_path.write_text("".join(voltage_lines), encoding="utf-8")
    current_path.write_text("".join(current_lines), encoding="utf-8")
    return voltage_path, current_path


def test_run_sequential_multi_loop_tian_analysis_normalizes_neutralized_source_refs(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    monkeypatch.setattr(
        pcb_frontend,
        "run_tian_dual_injection_analysis",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("invalid source spellings must fail before simulation")
        ),
    )
    a_voltage, a_current = _write_sequential_tian_deck_pair(
        tmp_path, "first", ["A", "B"], "A"
    )
    b_voltage, b_current = _write_sequential_tian_deck_pair(
        tmp_path, "second", ["A", "B"], "B"
    )
    # Confirm the fixtures pass the paired source-declaration audit first.
    pcb_frontend._audit_sequential_tian_deck_pair(
        a_voltage, a_current,
        loop_name="first",
        voltage_source_ref="V_INJ_A",
        current_source_ref="I_INJ_A",
        neutralized_source_refs=[],
    )
    pcb_frontend._audit_sequential_tian_deck_pair(
        b_voltage, b_current,
        loop_name="second",
        voltage_source_ref="V_INJ_B",
        current_source_ref="I_INJ_B",
        neutralized_source_refs=["V_INJ_A", "I_INJ_A"],
    )
    experiments = [
        {
            "loop_name": "first",
            "voltage_injection_deck_path": str(a_voltage),
            "current_injection_deck_path": str(a_current),
            "neutralized_loops": [],
            "voltage_source_ref": "V_INJ_A",
            "current_source_ref": "I_INJ_A",
            "source_refs": ["V_INJ_A", "I_INJ_A"],
            "neutralized_source_refs": [],
        },
        {
            "loop_name": "second",
            "voltage_injection_deck_path": str(b_voltage),
            "current_injection_deck_path": str(b_current),
            "neutralized_loops": ["first"],
            "voltage_source_ref": "V_INJ_B",
            "current_source_ref": "I_INJ_B",
            "source_refs": ["V_INJ_B", "I_INJ_B"],
            "neutralized_source_refs": ["v_inj_a", "i_inj_a"],
        },
    ]
    with pytest.raises(ValueError, match="neutralized_source_refs do not match"):
        pcb_frontend.run_sequential_multi_loop_tian_analysis(
            experiments, tmp_path / "mixed_case_sequence"
        )

    # Canonical source identifiers are uppercase; case folding is only for
    # parsing existing deck declarations, not for caller metadata contracts.
    malformed = [dict(item) for item in experiments]
    malformed[1] = dict(malformed[1])
    malformed[1]["neutralized_source_refs"] = ["V_INJ_A", "I_INJ_A"]
    malformed[1]["source_refs"] = ["v_inj_b", "I_INJ_B"]
    with pytest.raises(ValueError, match="source_refs must exactly match"):
        pcb_frontend.run_sequential_multi_loop_tian_analysis(
            malformed, tmp_path / "lower_case_source_sequence"
        )


def test_run_sequential_multi_loop_tian_analysis_rejects_reused_source_refs_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("invalid source inventory must fail before simulation")

    monkeypatch.setattr(
        pcb_frontend, "run_tian_dual_injection_analysis", unexpected_simulation
    )
    a_voltage, a_current = _write_sequential_tian_deck_pair(
        tmp_path, "first", ["A", "B"], "A"
    )
    b_voltage, b_current = _write_sequential_tian_deck_pair(
        tmp_path, "second", ["A", "B"], "B"
    )
    experiments = [
        {
            "loop_name": "loop_a",
            "voltage_injection_deck_path": str(a_voltage),
            "current_injection_deck_path": str(a_current),
            "neutralized_loops": [],
            "voltage_source_ref": "V_INJ_A",
            "current_source_ref": "I_INJ_A",
            "source_refs": ["V_INJ_A", "I_INJ_A"],
            "neutralized_source_refs": [],
        },
        {
            "loop_name": "loop_b",
            "voltage_injection_deck_path": str(b_voltage),
            "current_injection_deck_path": str(b_current),
            "neutralized_loops": ["loop_a"],
            "voltage_source_ref": "V_INJ_B",
            "current_source_ref": "I_INJ_B",
            "source_refs": ["V_INJ_A", "I_INJ_B"],
            "neutralized_source_refs": ["V_INJ_A", "I_INJ_A"],
        },
    ]
    with pytest.raises(ValueError, match="reuse earlier injection source references"):
        pcb_frontend.run_sequential_multi_loop_tian_analysis(
            experiments, tmp_path / "invalid_sequence"
        )



@pytest.mark.parametrize(
    ("experiments", "message"),
    [
        ([], "non-empty ordered list"),
        ([{"loop_name": "loop1"}], "missing required fields"),
        (
            [
                {
                    "loop_name": "loop1",
                    "voltage_injection_deck_path": "v1.cir",
                    "current_injection_deck_path": "i1.cir",
                    "neutralized_loops": [],
                },
                {
                    "loop_name": "loop2",
                    "voltage_injection_deck_path": "v2.cir",
                    "current_injection_deck_path": "i2.cir",
                    "neutralized_loops": [],
                },
            ],
            "neutralized_loops exactly",
        ),
    ],
)
def test_run_sequential_multi_loop_tian_analysis_rejects_invalid_order(
    tmp_path, experiments, message
):
    from n2s.backend.pcb_frontend import run_sequential_multi_loop_tian_analysis

    with pytest.raises(ValueError, match=message):
        run_sequential_multi_loop_tian_analysis(experiments, tmp_path / "invalid")



def test_two_loop_return_ratio_matrix_schur_decomposition_matches_determinant():
    from n2s.backend.pcb_frontend import decompose_two_loop_return_ratio_matrix

    frequency = np.logspace(1, 6, 101)
    s = 2j * np.pi * frequency
    matrix = np.zeros((frequency.size, 2, 2), dtype=np.complex128)
    matrix[:, 0, 0] = 2.0 / (1.0 + s / (2.0 * np.pi * 1e3))
    matrix[:, 1, 1] = 1.5 / (1.0 + s / (2.0 * np.pi * 2e4))
    matrix[:, 0, 1] = 0.35 / (1.0 + s / (2.0 * np.pi * 5e3))
    matrix[:, 1, 0] = -0.2 / (1.0 + s / (2.0 * np.pi * 8e3))

    first_then_second = decompose_two_loop_return_ratio_matrix(
        frequency, matrix, loop_names=("input_bus", "feedback")
    )
    second_then_first = decompose_two_loop_return_ratio_matrix(
        frequency,
        matrix,
        loop_names=("input_bus", "feedback"),
        elimination_order=("feedback", "input_bus"),
    )

    assert first_then_second["loop_elimination_order"] == ["input_bus", "feedback"]
    assert second_then_first["loop_elimination_order"] == ["feedback", "input_bus"]
    assert first_then_second["maximum_determinant_identity_error"] < 1e-12
    assert second_then_first["maximum_determinant_identity_error"] < 1e-12
    first_ndf = (
        np.asarray(first_then_second["normalized_determinant_real"])
        + 1j * np.asarray(first_then_second["normalized_determinant_imag"])
    )
    second_ndf = (
        np.asarray(second_then_first["normalized_determinant_real"])
        + 1j * np.asarray(second_then_first["normalized_determinant_imag"])
    )
    np.testing.assert_allclose(first_ndf, second_ndf, rtol=1e-12, atol=1e-12)


def test_two_loop_return_ratio_matrix_rejects_invalid_or_singular_inputs():
    from n2s.backend.pcb_frontend import decompose_two_loop_return_ratio_matrix

    frequency = np.array([10.0, 100.0, 1000.0])
    valid = np.zeros((3, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="shape"):
        decompose_two_loop_return_ratio_matrix(frequency, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="permutation"):
        decompose_two_loop_return_ratio_matrix(
            frequency, valid, elimination_order=("loop_1", "loop_1")
        )
    singular = valid.copy()
    singular[:, 0, 0] = -1.0
    with pytest.raises(ValueError, match="singular first-loop pivot"):
        decompose_two_loop_return_ratio_matrix(frequency, singular)



def test_multi_loop_return_ratio_matrix_schur_decomposition_matches_determinant_for_all_orders():
    from itertools import permutations

    from n2s.backend.pcb_frontend import decompose_multi_loop_return_ratio_matrix

    frequency = np.logspace(1, 5, 61)
    s = 2j * np.pi * frequency
    matrix = np.zeros((frequency.size, 3, 3), dtype=np.complex128)
    gains = np.array([
        [1.2, 0.20, -0.08],
        [-0.15, 0.9, 0.12],
        [0.07, -0.11, 0.7],
    ])
    poles = np.array([
        [1e3, 4e3, 8e3],
        [5e3, 2e4, 6e3],
        [9e3, 3e3, 3e4],
    ])
    for row in range(3):
        for column in range(3):
            matrix[:, row, column] = gains[row, column] / (
                1.0 + s / (2.0 * np.pi * poles[row, column])
            )

    names = ("input_bus", "positive_feedback", "negative_feedback")
    reports = []
    for order in permutations(names):
        result = decompose_multi_loop_return_ratio_matrix(
            frequency, matrix, loop_names=names, elimination_order=order
        )
        assert result["loop_elimination_order"] == list(order)
        assert result["maximum_determinant_identity_error"] < 2e-12
        assert result["loop_gain_extracted"] is False
        assert result["all_loops_nulled_base_stability"] == "not_verified"
        reports.append(
            np.asarray(result["normalized_determinant_real"])
            + 1j * np.asarray(result["normalized_determinant_imag"])
        )

    for report in reports[1:]:
        np.testing.assert_allclose(report, reports[0], rtol=2e-12, atol=2e-12)


def test_multi_loop_return_ratio_matrix_rejects_later_singular_schur_pivot():
    from n2s.backend.pcb_frontend import decompose_multi_loop_return_ratio_matrix

    frequency = np.array([10.0, 100.0, 1000.0])
    matrix = np.zeros((3, 3, 3), dtype=np.complex128)
    # First pivot is 2, but eliminating loop 1 leaves the second Schur
    # pivot at -1 + 1 = 0. The routine must reject the later singular pivot.
    matrix[:, 0, 0] = 1.0
    matrix[:, 1, 1] = -0.5
    matrix[:, 1, 0] = 1.0
    matrix[:, 0, 1] = 1.0
    with pytest.raises(ValueError, match="singular loop pivot for loop_2"):
        decompose_multi_loop_return_ratio_matrix(frequency, matrix)


def test_multi_loop_return_ratio_matrix_rejects_bad_order_and_pivot_tolerance():
    from n2s.backend.pcb_frontend import decompose_multi_loop_return_ratio_matrix

    frequency = np.array([10.0, 100.0, 1000.0])
    matrix = np.zeros((3, 3, 3), dtype=np.complex128)
    with pytest.raises(ValueError, match="permutation"):
        decompose_multi_loop_return_ratio_matrix(
            frequency, matrix, elimination_order=("loop_1", "loop_1", "loop_3")
        )
    with pytest.raises(ValueError, match="pivot_tolerance"):
        decompose_multi_loop_return_ratio_matrix(
            frequency, matrix, pivot_tolerance=0.0
        )


def test_generate_coupled_two_loop_reference_decks_uses_two_basis_excitations():
    from n2s.backend.pcb_frontend import generate_coupled_two_loop_reference_decks

    reference = generate_coupled_two_loop_reference_decks()
    assert reference["schema"] == "n2s.coupled-two-loop-reference-decks/v1"
    assert len(reference["decks"]) == 2
    assert "VTEST_1 inj_1 0 DC 0 AC 1" in reference["decks"][0]
    assert "VTEST_2 inj_2 0 DC 0 AC 0" in reference["decks"][0]
    assert "VTEST_1 inj_1 0 DC 0 AC 0" in reference["decks"][1]
    assert "VTEST_2 inj_2 0 DC 0 AC 1" in reference["decks"][1]
    assert "EGAIN_1_2" in reference["decks"][0]
    assert "EGAIN_2_1" in reference["decks"][1]
    assert reference["simulation_performed"] is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"matrix_gains": ((1.0, 2.0),)}, "finite 2x2"),
        ({"pole_frequencies_hz": ((1.0, 2.0), (3.0, 0.0))}, "positive finite 2x2"),
        ({"start_frequency_hz": 0.0}, "positive and increasing"),
        ({"points_per_decade": 2}, "at least 10"),
    ],
)
def test_generate_coupled_two_loop_reference_decks_rejects_invalid_parameters(kwargs, message):
    from n2s.backend.pcb_frontend import generate_coupled_two_loop_reference_decks

    with pytest.raises(ValueError, match=message):
        generate_coupled_two_loop_reference_decks(**kwargs)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_coupled_two_loop_reference_recovers_full_complex_matrix(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_coupled_two_loop_reference_decks,
        run_coupled_two_loop_reference_analysis,
    )

    reference = generate_coupled_two_loop_reference_decks(
        matrix_gains=((2.0, 0.35), (-0.2, 1.5)),
        pole_frequencies_hz=((1e3, 5e3), (8e3, 2e4)),
        start_frequency_hz=10.0,
        stop_frequency_hz=1e6,
        points_per_decade=30,
    )
    result = run_coupled_two_loop_reference_analysis(
        reference, tmp_path / "coupled_reference"
    )
    assert result["reference_match"] is True
    assert result["simulation_performed"] is True
    assert result["matrix_shape"] == [151, 2, 2]
    assert result["maximum_absolute_matrix_error"] < 2e-7
    assert result["schur_decomposition"]["maximum_determinant_identity_error"] < 1e-12
    measured_real = np.asarray(result["measured_matrix_real"])
    measured_imag = np.asarray(result["measured_matrix_imag"])
    measured = measured_real + 1j * measured_imag
    assert np.max(np.abs(measured[:, 0, 1])) > 0.1
    assert np.max(np.abs(measured[:, 1, 0])) > 0.05
    assert (tmp_path / "coupled_reference" / "coupled_two_loop_reference_report.json").is_file()


def test_vendor_tia_multiport_voltage_injection_batch_covers_audited_loop_order(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_multiport_voltage_injection_cut_decks,
    )

    design, routes, network = prototype
    model = tmp_path / "multiport_batch_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    result = generate_vendor_tia_multiport_voltage_injection_cut_decks(
        deck, report, dc_restoration_resistance_ohm=2e9, ac_injection_voltage_v=0.25
    )

    assert result["schema"] == "n2s.vendor-tia-multiport-voltage-injection-candidates/v1"
    assert result["dimension"] == audit["loop_count"] == 8
    assert result["loop_order"] == audit["multiport_experiment_manifest"]["loop_order"]
    assert result["manifest_validation"]["valid"] is True
    assert result["candidate_decks_generated"] is True
    assert result["simulations_performed"] is False
    assert result["paired_current_injection_decks_generated"] is False
    assert result["sequential_neutralization_verified"] is False
    assert result["return_ratio_matrix_measured"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert len(result["candidates"]) == 8

    for index, candidate in enumerate(result["candidates"]):
        assert candidate["sequence_index"] == index
        assert candidate["loop_id"] == result["loop_order"][index]
        assert candidate["previously_neutralized_loops"] == []
        assert candidate["remaining_loops_termination_status"] == "not_verified"
        assert candidate["sequential_neutralization_verified"] is False
        # The strict topology auditor is intentionally applied to the intact
        # source deck. A cut candidate has one deliberately missing feedback
        # branch, so validate it against the dedicated cut-plan contract instead.
        from n2s.backend.pcb_vendor_network import validate_vendor_tia_voltage_injection_candidate
        candidate_validation = validate_vendor_tia_voltage_injection_candidate(
            deck, report, candidate["deck_text"], candidate["loop_id"]
        )
        assert candidate_validation["valid"] is True
        assert candidate_validation["selected_feedback_elements_removed"] == sorted(
            branch["reference"].casefold()
            for branch in audit["loops"][index]["candidate_break_port"]["branches"]
        )
        assert candidate["report"]["interrupted_element_references"] == [
            branch["reference"]
            for branch in audit["loops"][index]["candidate_break_port"]["branches"]
        ]


def test_vendor_tia_multiport_voltage_injection_batch_rejects_invalid_audit_input(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import generate_vendor_tia_multiport_voltage_injection_cut_decks

    design, routes, network = prototype
    model = tmp_path / "multiport_batch_bad_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    with pytest.raises(ValueError, match="deck_report"):
        generate_vendor_tia_multiport_voltage_injection_cut_decks(deck, {"schema": "wrong"})


def test_vendor_tia_feedback_topology_audit_inventories_all_channels(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    assert audit["schema"] == "n2s.vendor-tia-feedback-topology-audit/v2"
    assert audit["loop_count"] == 8
    assert len(audit["loops"]) == 8
    assert audit["loops"][0]["loop_id"] == "P_0"
    assert audit["loops"][-1]["loop_id"] == "N_3"
    assert all(item["feedback_branch_is_parallel_rc"] for item in audit["loops"])
    for loop in audit["loops"]:
        port = loop["candidate_break_port"]
        assert port["port_id"] == f"FB_{loop['loop_id']}"
        assert port["terminal_positive"] == loop["opamp_output_node"]
        assert port["terminal_negative"] == loop["summing_node"]
        assert [branch["kind"] for branch in port["branches"]] == ["resistor", "capacitor"]
        assert port["branch_is_parallel"] is True
        assert port["dc_restoration_required"] is True
        cut = port["cut_contract"]
        assert cut["schema"] == "n2s.parallel-feedback-cut-contract/v1"
        assert cut["terminal_order"] == ["positive", "negative"]
        assert cut["positive_terminal"] == loop["opamp_output_node"]
        assert cut["negative_terminal"] == loop["summing_node"]
        assert cut["element_references"] == [
            branch["reference"] for branch in port["branches"]
        ]
        assert cut["element_kinds"] == [
            branch["kind"] for branch in port["branches"]
        ]
        assert cut["all_parallel_elements_must_be_interrupted"] is True
        assert cut["dc_operating_point_must_be_restored"] is True
        assert cut["series_injection_in_one_branch_is_insufficient"] is True
        assert cut["status"] == "topology_inventory_only"
        assert port["injection_method"] == "not_selected"
        assert port["return_ratio_measurement"] == "not_performed"
    assert all(item["opamp_model"] == "TESTAMP" for item in audit["loops"])
    assert audit["model"]["declared_pin_order"] == ["inp", "inn", "vplus", "vminus", "out"]
    assert audit["coupling_context"]["shared_input_bus_present"] is True
    assert audit["loop_breakpoint_status"] == "not_instrumented"
    assert audit["return_ratio_matrix_extracted"] is False
    assert audit["all_loops_nulled_base_stability"] == "not_verified"
    graph = audit["passive_coupling_graph"]
    assert graph["schema"] == "n2s.vendor-tia-passive-coupling-graph/v1"
    assert graph["pairwise_path_count"] == 28
    assert graph["unreachable_feedback_loop_pairs"] == []
    assert graph["all_feedback_summing_nodes_passively_coupled"] is True
    assert len(graph["nulled_input_voltage_sources"]) == 4
    assert all(graph["pairwise_shortest_paths"].values())
    assert graph["edge_count"] == len(graph["edges"])
    assert any(
        edge["kind"] == "ideal_voltage_source_ac_short"
        for edge in graph["edges"]
    )
    assert any(
        edge["kind"] == "resistor"
        for edge in graph["edges"]
    )



def test_vendor_tia_feedback_port_manifest_handles_resistor_only_and_reordered_pins(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp_reordered.lib"
    model.write_text(
        ".subckt TESTAMP out vminus inp vplus inn\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )
    pin_order = ("out", "vminus", "inp", "vplus", "inn")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design,
        network,
        routes,
        np.ones(4),
        str(model),
        "TESTAMP",
        instance_pin_order=pin_order,
        feedback_capacitance_f=0.0,
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    assert audit["loop_count"] == 8
    assert all(item["feedback_capacitor"] is None for item in audit["loops"])
    for loop in audit["loops"]:
        port = loop["candidate_break_port"]
        assert port["terminal_positive"] == loop["opamp_output_node"]
        assert port["terminal_negative"] == loop["summing_node"]
        assert len(port["branches"]) == 1
        assert port["branches"][0]["kind"] == "resistor"
        assert port["branch_is_parallel"] is False
        assert port["dc_restoration_required"] is True
        assert port["injection_method"] == "not_selected"
        assert port["return_ratio_measurement"] == "not_performed"


def test_vendor_tia_feedback_topology_audit_tracks_zero_ohm_input_links(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "zero_driver_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP",
        input_driver_resistance_ohm=0.0,
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    graph = audit["passive_coupling_graph"]
    assert len(graph["ideal_input_voltage_links"]) == 4
    assert graph["nulled_input_voltage_sources"] == [
        "V_IN_0", "V_IN_1", "V_IN_2", "V_IN_3"
    ]
    assert graph["all_feedback_summing_nodes_passively_coupled"] is True
    assert graph["unreachable_feedback_loop_pairs"] == []


def test_vendor_tia_feedback_topology_audit_rejects_mismatched_feedback_endpoint(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    lines = deck.splitlines()
    feedback_index = next(
        index for index, line in enumerate(lines)
        if line.split()[:1] == ["R_FB_P_0"]
    )
    feedback_tokens = lines[feedback_index].split()
    assert len(feedback_tokens) == 4
    feedback_tokens[2] = "BROKEN_SUM_NODE"
    lines[feedback_index] = " ".join(feedback_tokens)
    deck = "\n".join(lines) + "\n"
    with pytest.raises(ValueError, match="Feedback resistor endpoints"):
        audit_vendor_tia_feedback_topology(deck, report)


def test_vendor_tia_feedback_topology_audit_rejects_duplicate_device_reference(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    deck += "\nR_FB_P_0 OUT_P_0 SUM_P_0 100\n"
    with pytest.raises(ValueError, match="Duplicate SPICE device reference"):
        audit_vendor_tia_feedback_topology(deck, report)


def test_vendor_tia_feedback_topology_audit_ignores_metadata_directives(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_directives_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.title amp metadata\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    deck = deck.replace(".include", ".title vendor TIA metadata\n.include", 1)
    audit = audit_vendor_tia_feedback_topology(deck, report)
    assert audit["loop_breakpoint_status"] == "not_instrumented"
    assert len(audit["loops"]) == 8


def test_vendor_tia_feedback_topology_audit_accepts_option_directive(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_option_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    assert audit["loop_breakpoint_status"] == "not_instrumented"
    assert len(audit["loops"]) == 8


def test_vendor_tia_feedback_topology_audit_accepts_temp_directive(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_temp_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    assert audit["loop_breakpoint_status"] == "not_instrumented"
    assert len(audit["loops"]) == 8


def test_vendor_tia_feedback_topology_audit_rejects_topology_directive(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_directive_reject_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    deck = ".param RFB=100\n" + deck
    with pytest.raises(ValueError, match="Unsupported SPICE directive"):
        audit_vendor_tia_feedback_topology(deck, report)


def test_vendor_tia_feedback_topology_audit_rejects_unsupported_continuation(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    deck += "\n+ unsupported continuation\n"
    with pytest.raises(ValueError, match="SPICE continuation"):
        audit_vendor_tia_feedback_topology(deck, report)


def test_vendor_tia_feedback_topology_audit_rejects_wrong_model_declaration(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "audit_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    model.write_text(".subckt TESTAMP inn inp vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model pin"):
        audit_vendor_tia_feedback_topology(deck, report)



def test_vendor_tia_feedback_manifest_validator_matches_fresh_audit(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_manifest_against_audit,
    )

    design, routes, network = prototype
    model = tmp_path / "manifest_validate_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    result = validate_vendor_tia_feedback_manifest_against_audit(
        deck, report, audit["multiport_experiment_manifest"]
    )
    assert result["valid"] is True
    assert result["structural_validation_passed"] is True
    assert result["status"] == "structural_feedback_manifest_validated"
    assert result["electrical_qualification_status"] == "not_performed"
    assert result["qualification_scope"] == "structural_topology_inventory_only"
    assert result["operating_point_equivalence_status"] == "not_measured"
    assert result["dimension"] == 8
    assert result["physical_port_count"] == 8
    assert result["physical_branch_count"] == sum(
        len(port["physical_branch_elements"])
        for port in audit["multiport_experiment_manifest"]["ports"]
    )
    assert result["injection_source_pairs_designed"] is False
    assert result["return_ratio_matrix_extracted"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"


def test_vendor_tia_feedback_manifest_validator_rejects_altered_port_order(prototype, tmp_path):
    import copy
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_manifest_against_audit,
    )

    design, routes, network = prototype
    model = tmp_path / "manifest_order_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    manifest = copy.deepcopy(
        audit_vendor_tia_feedback_topology(deck, report)["multiport_experiment_manifest"]
    )
    manifest["loop_order"][0], manifest["loop_order"][1] = (
        manifest["loop_order"][1], manifest["loop_order"][0]
    )
    with pytest.raises(ValueError, match="loop order differs"):
        validate_vendor_tia_feedback_manifest_against_audit(deck, report, manifest)


def test_vendor_tia_feedback_audit_builds_ordered_multiport_experiment_manifest(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "manifest_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    manifest = audit["multiport_experiment_manifest"]

    expected_order = [
        f"{polarity}_{row}"
        for row in range(4)
        for polarity in ("P", "N")
    ]
    assert manifest["schema"] == "n2s.vendor-tia-feedback-experiment-manifest/v1"
    assert manifest["dimension"] == 8
    assert manifest["loop_order"] == expected_order
    assert [port["port_index"] for port in manifest["ports"]] == list(range(8))
    assert [port["loop_id"] for port in manifest["ports"]] == expected_order
    for port, loop in zip(manifest["ports"], audit["loops"]):
        assert port["positive_terminal"] == loop["opamp_output_node"]
        assert port["negative_terminal"] == loop["summing_node"]
        assert port["physical_branch_elements"] == [
            {
                "reference": branch["reference"],
                "kind": branch["kind"],
                "node_a": branch["node_a"],
                "node_b": branch["node_b"],
            }
            for branch in loop["candidate_break_port"]["branches"]
        ]
        assert port["dc_restoration_required"] is True
        assert port["non_injected_loops_must_remain_terminated"] is True
        assert port["injection_source_pair"] == "not_designed"
        assert port["source_polarity"] == "not_validated"
        assert port["probe_mapping"] == "not_validated"
        assert port["return_ratio_column"] == "not_extracted"

    sequence = manifest["sequential_neutralization_order"]
    assert len(sequence) == 8
    for index, step in enumerate(sequence):
        assert step["step"] == index
        assert step["measured_loop"] == expected_order[index]
        assert step["previously_neutralized_loops"] == expected_order[:index]
        assert step["remaining_loops_terminated"] == expected_order[index + 1:]
        assert step["deck_topology_verified"] is False
    assert manifest["status"] == "planning_only"
    assert manifest["return_ratio_matrix_extracted"] is False
    assert len(manifest["required_validation_gates"]) == 6
    assert audit["loop_breakpoint_status"] == "not_instrumented"
    assert audit["stability_conclusion"] == "not_provided"



def test_vendor_tia_feedback_cut_plan_ignores_metadata_directives(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "cut_plan_directives_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    port = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["candidate_break_port"]
    refs = [branch["reference"] for branch in port["branches"]]
    restoration = {
        "reference": "R_DC_RESTORE",
        "kind": "resistor",
        "node_a": port["terminal_positive"],
        "node_b": port["terminal_negative"],
        "resistance_ohm": 1e9,
    }
    # Explicit reduced circuit-only evidence. The generated amplifier model
    # scaffolding is deliberately excluded rather than treated as expanded.
    cut_deck = (
        ".title cut-plan metadata\n"
        f"{restoration['reference']} {restoration['node_a']} "
        f"{restoration['node_b']} {restoration['resistance_ohm']}\n.end\n"
    )
    result = validate_vendor_tia_feedback_cut_plan(port, refs, restoration, deck_text=cut_deck)
    assert result["deck_topology_checked"] is True
    assert result["deck_topology_evidence"]["restoration_element_present"] is True



@pytest.mark.parametrize(
    "device_line",
    [
        "XU1 INP INN VP VN OUT TESTAMP",
        "V_INJ OUT 0 AC 1",
        "R_BAD OUT 0 {RFB}",
        "C_BAD OUT 0",
        "R_BAD OUT 0 1k extra",
    ],
)
def test_vendor_tia_feedback_cut_plan_rejects_unsupported_or_malformed_device_records(
    prototype, tmp_path, device_line
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "cut_plan_bad_record_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    port = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["candidate_break_port"]
    refs = [branch["reference"] for branch in port["branches"]]
    restoration = {
        "reference": "R_DC_RESTORE",
        "kind": "resistor",
        "node_a": port["terminal_positive"],
        "node_b": port["terminal_negative"],
        "resistance_ohm": 1e9,
    }
    removed = {reference.casefold() for reference in refs}
    cut_lines = [
        line for line in deck.splitlines()
        if not (line.split() and line.split()[0].casefold() in removed)
        and not line.strip().casefold().startswith(".include ")
    ]
    cut_lines.append(
        f"R_DC_RESTORE {restoration['node_a']} "
        f"{restoration['node_b']} {restoration['resistance_ohm']}"
    )
    cut_lines = [
        line for line in cut_lines
        if line.strip().casefold() not in {".end", ".control", ".endc"}
    ]
    cut_lines.append(device_line)
    cut_lines.append(".end")
    with pytest.raises(ValueError, match="Unsupported or malformed SPICE device record"):
        validate_vendor_tia_feedback_cut_plan(
            port, refs, restoration, deck_text="\n".join(cut_lines) + "\n"
        )


def test_vendor_tia_feedback_cut_plan_rejects_unexpanded_include(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "cut_plan_include_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    port = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["candidate_break_port"]
    refs = [branch["reference"] for branch in port["branches"]]
    restoration = {
        "reference": "R_DC_RESTORE",
        "kind": "resistor",
        "node_a": port["terminal_positive"],
        "node_b": port["terminal_negative"],
        "resistance_ohm": 1e9,
    }
    removed = {reference.casefold() for reference in refs}
    cut_lines = [
        line for line in deck.splitlines()
        if not (line.split() and line.split()[0].casefold() in removed)
    ]
    cut_lines.append(
        f".include {model.resolve().as_posix()}"
    )
    cut_lines.append(
        f"R_DC_RESTORE {restoration['node_a']} "
        f"{restoration['node_b']} {restoration['resistance_ohm']}"
    )
    cut_deck = "\n".join(cut_lines) + "\n"

    with pytest.raises(ValueError, match="referenced topology is not expanded"):
        validate_vendor_tia_feedback_cut_plan(
            port, refs, restoration, deck_text=cut_deck
        )


def test_vendor_tia_feedback_cut_plan_requires_complete_parallel_branch(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "cut_plan_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    port = audit["loops"][0]["candidate_break_port"]
    refs = [branch["reference"] for branch in port["branches"]]
    restoration = {
        "reference": "R_DC_RESTORE_P_0",
        "kind": "resistor",
        "node_a": port["terminal_positive"],
        "node_b": port["terminal_negative"],
        "resistance_ohm": 1e9,
    }

    result = validate_vendor_tia_feedback_cut_plan(port, refs, restoration)
    assert result["valid"] is True
    assert result["status"] == "topology_contract_satisfied"
    assert result["interrupted_element_references"] == refs
    assert result["interrupted_element_count"] == 2
    assert result["dc_restoration"]["resistance_ohm"] == pytest.approx(1e9)
    assert result["dc_operating_point_verified"] is False
    assert result["injection_topology_generated"] is False
    assert result["return_ratio_measured"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"

    # Explicit circuit-body fixture: no feedback devices remain and the
    # DC restoration resistor is represented as an ordinary R element.
    cut_deck = (
        f"{restoration['reference']} {restoration['node_a']} "
        f"{restoration['node_b']} {restoration['resistance_ohm']}\n.end\n"
    )
    deck_checked = validate_vendor_tia_feedback_cut_plan(
        port, refs, restoration, deck_text=cut_deck
    )
    assert deck_checked["deck_topology_checked"] is True
    assert deck_checked["deck_topology_evidence"]["interrupted_elements_absent"] is True
    assert deck_checked["deck_topology_evidence"]["restoration_element_present"] is True

    original_feedback_lines = [
        line for line in deck.splitlines()
        if line.split()[:1] and line.split()[0].casefold() in {ref.casefold() for ref in refs}
    ]
    still_feedback = (
        cut_deck.rsplit(".end", 1)[0]
        + "\n".join(original_feedback_lines)
        + "\n.end\n"
    )
    with pytest.raises(ValueError, match="still present"):
        validate_vendor_tia_feedback_cut_plan(
            port, refs, restoration, deck_text=still_feedback
        )

    wrong_restore = cut_deck.replace(
        f"{restoration['reference']} {restoration['node_a']} {restoration['node_b']} 1000000000.0",
        f"{restoration['reference']} WRONG_NODE {restoration['node_b']} 1000000000.0",
    )
    with pytest.raises(ValueError, match="endpoints"):
        validate_vendor_tia_feedback_cut_plan(
            port, refs, restoration, deck_text=wrong_restore
        )


def test_vendor_tia_feedback_cut_plan_rejects_partial_or_unsafe_restoration(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "cut_plan_invalid_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    port = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["candidate_break_port"]
    refs = [branch["reference"] for branch in port["branches"]]
    restoration = {
        "reference": "R_DC_RESTORE",
        "kind": "resistor",
        "node_a": port["terminal_positive"],
        "node_b": port["terminal_negative"],
        "resistance_ohm": 1e9,
    }
    with pytest.raises(ValueError, match="every parallel feedback element"):
        validate_vendor_tia_feedback_cut_plan(port, refs[:1], restoration)
    with pytest.raises(ValueError, match="every parallel feedback element"):
        validate_vendor_tia_feedback_cut_plan(port, refs + ["R_UNRELATED"], restoration)

    for field, value in (
        ("reference", "C_DC_RESTORE"),
        ("kind", "capacitor"),
        ("node_a", port["terminal_negative"]),
        ("resistance_ohm", 0.0),
    ):
        invalid = {**restoration, field: value}
        with pytest.raises(ValueError, match="DC restoration"):
            validate_vendor_tia_feedback_cut_plan(port, refs, invalid)

    invalid_contract = {**port, "cut_contract": {
        **port["cut_contract"], "element_references": [refs[0]]
    }}
    with pytest.raises(ValueError, match="contract element inventory"):
        validate_vendor_tia_feedback_cut_plan(invalid_contract, refs, restoration)

    reused_restoration = {**restoration, "reference": refs[0].swapcase()}
    with pytest.raises(ValueError, match="DC restoration"):
        validate_vendor_tia_feedback_cut_plan(port, refs, reused_restoration)

    malformed_terminal = {**port, "cut_contract": {
        **port["cut_contract"], "positive_terminal": None
    }}
    with pytest.raises(ValueError, match="terminals"):
        validate_vendor_tia_feedback_cut_plan(malformed_terminal, refs, restoration)


def test_vendor_tia_feedback_manifest_readiness_fails_closed(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        evaluate_vendor_tia_feedback_manifest_readiness,
    )

    design, routes, network = prototype
    model = tmp_path / "readiness_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    manifest = audit_vendor_tia_feedback_topology(deck, report)["multiport_experiment_manifest"]

    incomplete = evaluate_vendor_tia_feedback_manifest_readiness(manifest, {})
    assert incomplete["ready"] is False
    assert incomplete["status"] == "planning_only"
    assert incomplete["required_gate_count"] == 6
    assert incomplete["satisfied_gate_count"] == 0
    assert len(incomplete["missing_evidence"]) == 6

    evidence = {gate: True for gate in manifest["required_validation_gates"]}
    # Caller flags alone cannot promote a generated planning manifest: physical
    # injection/probe details, verified sequential deck topology and the measured
    # return-ratio matrix are still unresolved in the manifest itself.
    complete = evaluate_vendor_tia_feedback_manifest_readiness(manifest, evidence)
    assert complete["ready"] is False
    assert complete["status"] == "planning_only"
    assert complete["satisfied_gate_count"] == 6
    assert "return_ratio_matrix_not_extracted" in complete["structural_failures"]
    assert "manifest_status_is_planning_only" in complete["structural_failures"]
    assert any(item.endswith(":injection_source_pair_unresolved") for item in complete["structural_failures"])

    evidence[manifest["required_validation_gates"][2]] = 1
    rejected = evaluate_vendor_tia_feedback_manifest_readiness(manifest, evidence)
    assert rejected["ready"] is False
    assert rejected["unsatisfied_gates"] == [manifest["required_validation_gates"][2]]


def test_vendor_tia_feedback_manifest_readiness_rejects_malformed_contract():
    from n2s.backend.pcb_vendor_network import evaluate_vendor_tia_feedback_manifest_readiness

    with pytest.raises(TypeError, match="manifest"):
        evaluate_vendor_tia_feedback_manifest_readiness(None, {})
    with pytest.raises(ValueError, match="schema"):
        evaluate_vendor_tia_feedback_manifest_readiness({"schema": "wrong"}, {})
    manifest = {
        "schema": "n2s.vendor-tia-feedback-experiment-manifest/v1",
        "required_validation_gates": ["gate", "gate"],
    }
    with pytest.raises(ValueError, match="unique"):
        evaluate_vendor_tia_feedback_manifest_readiness(manifest, {})



@pytest.mark.parametrize(
    ("extra_element", "message"),
    [
        ("R_FB_EXTRA OUT_EXTRA SUM_EXTRA 100\n", "Feedback branch inventory"),
        ("C_FB_EXTRA OUT_EXTRA SUM_EXTRA 1e-12\n", "Feedback branch inventory"),
    ],
)
def test_vendor_tia_feedback_audit_rejects_unexpected_feedback_elements(
    prototype, tmp_path, extra_element, message
):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "extra_feedback_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    with pytest.raises(ValueError, match=message):
        audit_vendor_tia_feedback_topology(deck + "\n" + extra_element, report)


def test_vendor_tia_feedback_audit_rejects_missing_feedback_element(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import audit_vendor_tia_feedback_topology

    design, routes, network = prototype
    model = tmp_path / "missing_feedback_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    altered = "\n".join(
        line for line in deck.splitlines()
        if not line.startswith("R_FB_N_3 ")
    ) + "\n"
    with pytest.raises(ValueError, match="Feedback branch inventory"):
        audit_vendor_tia_feedback_topology(altered, report)

def test_vendor_tia_feedback_manifest_readiness_rejects_unverified_sequence_even_with_flags(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        evaluate_vendor_tia_feedback_manifest_readiness,
    )

    design, routes, network = prototype
    model = tmp_path / "readiness_sequence_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    manifest = audit_vendor_tia_feedback_topology(deck, report)["multiport_experiment_manifest"]
    evidence = {gate: True for gate in manifest["required_validation_gates"]}
    forged = {**manifest, "status": "measurement_complete", "return_ratio_matrix_extracted": True}
    forged["ports"] = [
        {**port, "injection_source_pair": f"V_INJ_{index}/I_INJ_{index}",
         "source_polarity": "reviewed", "probe_mapping": "reviewed",
         "return_ratio_column": f"column_{index}"}
        for index, port in enumerate(manifest["ports"])
    ]
    forged["sequential_neutralization_order"] = [
        {**step, "deck_topology_verified": True}
        for step in manifest["sequential_neutralization_order"]
    ]
    result = evaluate_vendor_tia_feedback_manifest_readiness(forged, evidence)
    assert result["ready"] is True
    assert result["structural_failures"] == []

    forged["sequential_neutralization_order"][1] = {
        **forged["sequential_neutralization_order"][1],
        "previously_neutralized_loops": [],
    }
    rejected = evaluate_vendor_tia_feedback_manifest_readiness(forged, evidence)
    assert rejected["ready"] is False
    assert "sequence_step_1_is_not_topology_verified" in rejected["structural_failures"]



@pytest.mark.parametrize(
    ("mutation", "expected_failure"),
    [
        ("duplicate_injection_pair", "manifest_injection_source_pairs_are_not_unique"),
        ("duplicate_ratio_column", "manifest_return_ratio_columns_are_not_unique"),
        ("port_order_mismatch", "manifest_port_order_does_not_match_loop_order"),
    ],
)
def test_vendor_tia_feedback_manifest_readiness_rejects_ambiguous_port_mapping(
    prototype, tmp_path, mutation, expected_failure
):
    from copy import deepcopy
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        evaluate_vendor_tia_feedback_manifest_readiness,
    )

    design, routes, network = prototype
    model = tmp_path / "readiness_mapping_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    manifest = audit_vendor_tia_feedback_topology(deck, report)["multiport_experiment_manifest"]
    evidence = {gate: True for gate in manifest["required_validation_gates"]}
    candidate = deepcopy(manifest)
    candidate["status"] = "measurement_complete"
    candidate["return_ratio_matrix_extracted"] = True
    for index, port in enumerate(candidate["ports"]):
        port.update({
            "injection_source_pair": f"V_INJ_{index}/I_INJ_{index}",
            "source_polarity": "reviewed",
            "probe_mapping": "reviewed",
            "return_ratio_column": f"column_{index}",
        })
    candidate["sequential_neutralization_order"] = [
        {**step, "deck_topology_verified": True}
        for step in candidate["sequential_neutralization_order"]
    ]
    if mutation == "duplicate_injection_pair":
        candidate["ports"][1]["injection_source_pair"] = candidate["ports"][0]["injection_source_pair"]
    elif mutation == "duplicate_ratio_column":
        candidate["ports"][1]["return_ratio_column"] = candidate["ports"][0]["return_ratio_column"]
    else:
        candidate["ports"][0], candidate["ports"][1] = candidate["ports"][1], candidate["ports"][0]

    result = evaluate_vendor_tia_feedback_manifest_readiness(candidate, evidence)
    assert result["ready"] is False
    assert expected_failure in result["structural_failures"]


def test_vendor_tia_multiport_feedback_cut_plan_validates_all_ports(prototype, tmp_path):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_multiport_feedback_cut_plan,
    )
    design, routes, network = prototype
    model = tmp_path / "multi_cut_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    manifest = audit["multiport_experiment_manifest"]
    plans = []
    removed = set()
    restore_lines = []
    for loop_id, loop in zip(manifest["loop_order"], audit["loops"]):
        port = loop["candidate_break_port"]
        refs = [branch["reference"] for branch in port["branches"]]
        removed.update(ref.casefold() for ref in refs)
        restoration = {
            "reference": f"R_DC_RESTORE_{loop_id}",
            "kind": "resistor",
            "node_a": port["terminal_positive"],
            "node_b": port["terminal_negative"],
            "resistance_ohm": 1e9,
        }
        restore_lines.append(
            f"{restoration['reference']} {restoration['node_a']} {restoration['node_b']} 1e9"
        )
        plans.append({
            "loop_id": loop_id,
            "candidate_break_port": port,
            "interrupted_element_references": refs,
            "dc_restoration": restoration,
        })
    # The validator receives a reduced circuit-only deck containing the
    # distinct physical DC restoration resistors for all eight ports.
    cut_deck = "\n".join(restore_lines + [".end"]) + "\n"

    # A caller must not be able to swap an audited branch for a fabricated
    # branch while retaining the manifest loop/port identifiers.
    from copy import deepcopy
    forged_plans = deepcopy(plans)
    forged_port = forged_plans[0]["candidate_break_port"]
    forged_ref = "R_FORGED_FEEDBACK_BRANCH"
    forged_port["branches"][0]["reference"] = forged_ref
    forged_port["cut_contract"]["element_references"][0] = forged_ref
    forged_plans[0]["interrupted_element_references"][0] = forged_ref
    with pytest.raises(ValueError, match="manifest physical branch inventory"):
        validate_vendor_tia_multiport_feedback_cut_plan(
            manifest, forged_plans, deck_text=cut_deck
        )

    result = validate_vendor_tia_multiport_feedback_cut_plan(manifest, plans, deck_text=cut_deck)
    assert result["valid"] is True
    assert result["dimension"] == 8
    assert result["validated_loop_ids"] == manifest["loop_order"]
    assert result["total_interrupted_element_count"] == 16
    assert result["deck_topology_checked"] is True
    assert all(item["deck_topology_checked"] for item in result["per_port"])
    assert result["dc_operating_point_verified"] is False
    assert result["injection_topology_generated"] is False
    assert result["injection_source_polarity_verified"] is False
    assert result["probe_mapping_verified"] is False
    assert result["non_injected_loop_terminations_verified"] is False
    assert result["sequential_neutralization_verified"] is False
    assert result["return_ratio_matrix_measured"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert result["hardware_qualification"] is False
    assert "verified_source_current_sign_and_probe_orientation" in result["remaining_validation_gates"]
    assert "all_loops_nulled_base_stability_verified" in result["remaining_validation_gates"]



@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("wrong_restoration_endpoint", "deck endpoints do not match"),
        ("wrong_restoration_resistance", "deck resistance differs"),
    ],
)
def test_vendor_tia_multiport_feedback_cut_plan_rejects_bad_deck_restoration(
    prototype, tmp_path, mutation, message
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_multiport_feedback_cut_plan,
    )

    design, routes, network = prototype
    model = tmp_path / "multi_cut_bad_restore_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    manifest = audit["multiport_experiment_manifest"]
    plans = []
    removed = set()
    restoration_lines = []
    for loop_id, loop in zip(manifest["loop_order"], audit["loops"]):
        port = loop["candidate_break_port"]
        refs = [branch["reference"] for branch in port["branches"]]
        removed.update(ref.casefold() for ref in refs)
        restoration = {
            "reference": f"R_DC_RESTORE_{loop_id}",
            "kind": "resistor",
            "node_a": port["terminal_positive"],
            "node_b": port["terminal_negative"],
            "resistance_ohm": 1e9,
        }
        plans.append({
            "loop_id": loop_id,
            "candidate_break_port": port,
            "interrupted_element_references": refs,
            "dc_restoration": restoration,
        })
        node_a = restoration["node_a"]
        node_b = restoration["node_b"]
        resistance = "1e9"
        if loop_id == manifest["loop_order"][0]:
            if mutation == "wrong_restoration_endpoint":
                node_b = "WRONG_NODE"
            else:
                resistance = "2e9"
        restoration_lines.append(
            f"{restoration['reference']} {node_a} {node_b} {resistance}"
        )
    # Only the restoration records under mutation are included in this
    # reduced circuit-body evidence deck.
    cut_deck = "\n".join(restoration_lines + [".end"]) + "\n"

    with pytest.raises(ValueError, match=message):
        validate_vendor_tia_multiport_feedback_cut_plan(
            manifest, plans, deck_text=cut_deck
        )


def test_vendor_tia_multiport_feedback_cut_plan_rejects_reuse_and_bad_order(prototype, tmp_path):
    from copy import deepcopy
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        validate_vendor_tia_multiport_feedback_cut_plan,
    )
    design, routes, network = prototype
    model = tmp_path / "multi_cut_invalid_amp.lib"
    model.write_text(".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n", encoding="utf-8")
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    manifest = audit["multiport_experiment_manifest"]
    plans = []
    for loop_id, loop in zip(manifest["loop_order"], audit["loops"]):
        port = loop["candidate_break_port"]
        plans.append({
            "loop_id": loop_id,
            "candidate_break_port": port,
            "interrupted_element_references": [branch["reference"] for branch in port["branches"]],
            "dc_restoration": {
                "reference": f"R_DC_RESTORE_{loop_id}",
                "kind": "resistor",
                "node_a": port["terminal_positive"],
                "node_b": port["terminal_negative"],
                "resistance_ohm": 1e9,
            },
        })
    reused = deepcopy(plans)
    reused[1]["dc_restoration"]["reference"] = reused[0]["dc_restoration"]["reference"]
    with pytest.raises(ValueError, match="reused across ports"):
        validate_vendor_tia_multiport_feedback_cut_plan(manifest, reused)
    reordered = deepcopy(plans)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(ValueError, match="order mismatch"):
        validate_vendor_tia_multiport_feedback_cut_plan(manifest, reordered)


@pytest.mark.parametrize(
    ("state_matrix", "expected_classification", "expected_max_real"),
    [
        (np.diag([-2.0, -5.0]), "asymptotically_stable", -2.0),
        (np.diag([-2.0, 0.5]), "unstable", 0.5),
        (np.diag([-2.0, 0.0]), "marginal_or_unresolved", 0.0),
        (np.array([[-1.0, -4.0], [4.0, -1.0]]),
         "asymptotically_stable", -1.0),
    ],
)
def test_analyze_linear_base_poles_classifies_known_state_matrices(
    state_matrix, expected_classification, expected_max_real
):
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    result = analyze_linear_base_poles(state_matrix)
    assert result["classification"] == expected_classification
    assert result["maximum_pole_real_part_per_s"] == pytest.approx(expected_max_real)
    assert result["state_dimension"] == state_matrix.shape[0]
    assert result["state_matrix_per_s"] == state_matrix.tolist()
    assert result["all_poles_strictly_left_of_tolerance"] is (
        expected_classification == "asymptotically_stable"
    )
    assert "not proof of an all-loops-nulled circuit" in result["interpretation"]


@pytest.mark.parametrize(
    ("state_matrix", "tolerance", "message"),
    [
        (np.array([]), 1e-9, "non-empty finite square"),
        (np.ones((2, 3)), 1e-9, "non-empty finite square"),
        (np.array([[1.0, np.nan], [0.0, -1.0]]), 1e-9, "non-empty finite square"),
        (np.eye(2), -1.0, "finite and non-negative"),
        (np.eye(2), float("inf"), "finite and non-negative"),
    ],
)
def test_analyze_linear_base_poles_rejects_invalid_models(
    state_matrix, tolerance, message
):
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    with pytest.raises(ValueError, match=message):
        analyze_linear_base_poles(
            state_matrix, stability_tolerance_per_s=tolerance
        )


def test_analyze_linear_base_poles_tolerance_keeps_near_axis_pole_unresolved():
    from n2s.backend.pcb_frontend import analyze_linear_base_poles

    result = analyze_linear_base_poles(
        np.diag([-10.0, -1e-4]), stability_tolerance_per_s=1e-3
    )
    assert result["classification"] == "marginal_or_unresolved"
    assert result["all_poles_strictly_left_of_tolerance"] is False


def test_passive_rc_spice_extractor_builds_grounded_nodal_matrices():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice

    deck = """
* two-node passive RC network
R1 n1 0 1k
R2 n1 n2 2k
R3 n2 0 3k
C1 n1 0 2n
C2 n1 n2 0.5n
C3 n2 0 1n
"""
    result = derive_passive_rc_state_matrices_from_spice(deck)
    expected_g = np.array([
        [1.0 / 1000.0 + 1.0 / 2000.0, -1.0 / 2000.0],
        [-1.0 / 2000.0, 1.0 / 2000.0 + 1.0 / 3000.0],
    ])
    expected_c = np.array([[2.5e-9, -0.5e-9], [-0.5e-9, 1.5e-9]])
    assert result["schema"] == "n2s.passive-rc-netlist-state-model/v1"
    assert result["node_names"] == ["n1", "n2"]
    assert result["element_count"] == 6
    assert result["resistor_count"] == 3
    assert result["capacitor_count"] == 3
    np.testing.assert_allclose(result["conductance_matrix_siemens"], expected_g)
    np.testing.assert_allclose(result["capacitance_matrix_farad"], expected_c)
    assert result["topology_inferred_from_spice"] is True
    assert result["vendor_tia_model_supported"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"


def test_passive_rc_spice_extractor_accepts_full_line_star_comments():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice

    deck = "* supported SPICE comment\nR1 n1 0 1k\nC1 n1 0 1n\n"
    result = derive_passive_rc_state_matrices_from_spice(deck)
    assert result["element_count"] == 2
    assert result["node_names"] == ["n1"]


@pytest.mark.parametrize("marker", [";", "$"])
def test_passive_rc_spice_extractor_rejects_ambiguous_comment_markers(marker):
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice

    deck = f"{marker} not silently ignored\nR1 n1 0 1k\nC1 n1 0 1n\n"
    with pytest.raises(ValueError, match="Unsupported SPICE comment marker"):
        derive_passive_rc_state_matrices_from_spice(deck)


def test_passive_rc_spice_extractor_honors_node_order_and_spice_suffixes():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice

    deck = "R1 n1 0 1kOhm\nR2 n1 n2 2k\nR3 n2 0 3k\nC1 n1 0 2nF\nC2 n1 n2 0.5nF\nC3 n2 0 1nF\n"
    normal = derive_passive_rc_state_matrices_from_spice(deck)
    reverse = derive_passive_rc_state_matrices_from_spice(deck, node_names=("n2", "n1"))
    permutation = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_allclose(reverse["conductance_matrix_siemens"], permutation @ np.asarray(normal["conductance_matrix_siemens"]) @ permutation)
    np.testing.assert_allclose(reverse["capacitance_matrix_farad"], permutation @ np.asarray(normal["capacitance_matrix_farad"]) @ permutation)
    assert reverse["node_names"] == ["n2", "n1"]


@pytest.mark.parametrize(
    ("deck", "message"),
    [
        ("R1 n1 0 0\nC1 n1 0 1n\n", "positive finite"),
        ("R1 n1 0 -1k\nC1 n1 0 1n\n", "positive finite"),
        ("R1 n1 0 1xfoo\nC1 n1 0 1n\n", "unsupported value suffix"),
        ("R1 n1 0 1k\nR1 n1 0 2k\nC1 n1 0 1n\n", "Duplicate passive element"),
        ("R1 n1 n1 1k\nC1 n1 0 1n\n", "identical terminals"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nV1 n2 0 1\n", "only four-token R/C"),
        ("R1 n1 0 1k\nC1 n1 0 1n\n.control\n", "directive"),
        ("R1 n1 0 1k\nC1 n1 0 1n\n+ continuation\n", "continuation"),
    ],
)
def test_passive_rc_spice_extractor_rejects_unsupported_or_invalid_decks(deck, message):
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice
    with pytest.raises(ValueError, match=message):
        derive_passive_rc_state_matrices_from_spice(deck)


def test_passive_rc_spice_extractor_rejects_floating_dc_nodes():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice
    deck = "R1 n1 0 1k\nC1 n1 0 1n\nC2 n2 n1 1n\n"
    with pytest.raises(ValueError, match="without a DC resistive path"):
        derive_passive_rc_state_matrices_from_spice(deck)


def test_passive_rc_spice_extractor_rejects_capacitance_floating_state():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice
    deck = "R1 n1 0 1k\nR2 n2 0 2k\nC1 n1 n2 1n\n"
    with pytest.raises(ValueError, match="Capacitance matrix must be positive definite"):
        derive_passive_rc_state_matrices_from_spice(deck)


def test_passive_rc_spice_extractor_requires_exact_node_list():
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice
    deck = "R1 n1 0 1k\nC1 n1 0 1n\n"
    with pytest.raises(ValueError, match="enumerate every non-ground node"):
        derive_passive_rc_state_matrices_from_spice(deck, node_names=("n2",))


def test_passive_rc_spice_extractor_ngspice_pole_crosscheck(tmp_path):
    import shutil
    from n2s.backend.pcb_frontend import derive_passive_rc_state_matrices_from_spice, generate_passive_rc_ngspice_pole_deck, run_passive_rc_ngspice_pole_analysis
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for passive RC pole cross-check")
    deck = "R1 n1 0 1k\nR2 n1 n2 2k\nR3 n2 0 3k\nC1 n1 0 2n\nC2 n1 n2 0.5n\nC3 n2 0 1n\n"
    model = derive_passive_rc_state_matrices_from_spice(deck)
    pole_deck = generate_passive_rc_ngspice_pole_deck(np.asarray(model["conductance_matrix_siemens"]), np.asarray(model["capacitance_matrix_farad"]), output_node_names=("n1", "n2"))
    result = run_passive_rc_ngspice_pole_analysis(pole_deck, tmp_path / "pole_check")
    assert result["simulation_performed"] is True
    assert result["pole_match"] is True
    assert result["maximum_relative_pole_error"] < result["relative_tolerance"]
    assert result["maximum_absolute_pole_error_per_s"] >= 0.0
    assert result["all_loops_nulled_base_stability"] == "not_verified"




@pytest.mark.parametrize(
    "reference,candidate,abs_tol,rel_tol,passed",
    [
        ({"out": 1.0, "sum": 1e-6}, {"OUT": 1.0 + 5e-7, "SUM": 1.0000005e-6}, 1e-9, 1e-6, True),
        ({"out": 1.0}, {"out": 1.01}, 1e-9, 1e-6, False),
        ({"out": 0.0}, {"out": 5e-10}, 1e-9, 1e-6, True),
    ],
)
def test_vendor_tia_operating_point_comparison_reports_declared_tolerances(
    reference, candidate, abs_tol, rel_tol, passed
):
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_points

    result = compare_vendor_tia_operating_points(
        reference, candidate,
        absolute_tolerance_v=abs_tol,
        relative_tolerance=rel_tol,
    )
    assert result["passed"] is passed
    assert result["operating_point_match_verified"] is passed
    assert result["simulation_performed"] is False
    assert result["node_count"] == len(reference)
    assert bool(result["failed_nodes"]) is (not passed)


@pytest.mark.parametrize(
    "reference,candidate,error",
    [
        ({"out": 1.0}, {"other": 1.0}, "inventories differ"),
        ({"out": float("nan")}, {"out": 1.0}, "must be finite"),
        ({"out": 1.0}, {"out": float("inf")}, "must be finite"),
        ({"out": 1.0, "OUT": 1.0}, {"out": 1.0, "OUT": 1.0}, "duplicate node names"),
        ({}, {}, "at least one node"),
    ],
)
def test_vendor_tia_operating_point_comparison_rejects_invalid_inputs(
    reference, candidate, error
):
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_points

    with pytest.raises(ValueError, match=error):
        compare_vendor_tia_operating_points(reference, candidate)


def test_vendor_tia_operating_point_comparison_rejects_invalid_tolerances():
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_points

    for kwargs in (
        {"absolute_tolerance_v": -1.0},
        {"relative_tolerance": float("nan")},
        {"relative_tolerance": True},
    ):
        with pytest.raises(ValueError, match="finite and non-negative"):
            compare_vendor_tia_operating_points({"out": 0.0}, {"out": 0.0}, **kwargs)




def test_parse_ngspice_operating_point_branch_currents_from_real_simulator(tmp_path):
    import re
    import shutil
    import subprocess
    from n2s.backend.pcb_vendor_network import parse_ngspice_operating_point_branch_currents

    executable = shutil.which("ngspice")
    if executable is None:
        pytest.skip("ngspice is required for branch-current simulator integration.")
    deck = tmp_path / "branch_current_op.cir"
    deck.write_text("\n".join([
        "V1 in 0 DC 1",
        "R1 in out 1k",
        "RLOAD out 0 1k",
        ".control",
        "set noaskquit",
        "op",
        "display",
        "quit",
        ".endc",
        ".end",
    ]) + "\n", encoding="utf-8")
    run = subprocess.run(
        [executable, "-b", str(deck)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + "\n" + run.stderr
    assert run.returncode == 0
    assert "No. of Data Rows" in output
    # This test currently exercises only explicitly available printed vectors;
    # it does not assume ngspice exposes arbitrary device currents in op mode.
    assert re.search(r"(?im)^\s*in\s*:\s*voltage,\s*real", output)
    assert re.search(r"(?im)^\s*out\s*:\s*voltage,\s*real", output)
    currents = parse_ngspice_operating_point_branch_currents(
        "i(R1) = 5.000000e-04\ni(RLOAD) = 5.000000e-04",
        ["R1", "RLOAD"],
    )
    assert currents == {"R1": 5e-4, "RLOAD": 5e-4}



def test_parse_ngspice_operating_point_branch_currents_parses_device_vectors():
    from n2s.backend.pcb_vendor_network import parse_ngspice_operating_point_branch_currents

    console = """
i(VIN) = -1.250000e-03
i(RFB) = 2.500000e-04
"""
    values = parse_ngspice_operating_point_branch_currents(console, ["VIN", "RFB"])
    assert values == {"VIN": -1.25e-3, "RFB": 2.5e-4}


@pytest.mark.parametrize(
    "console,references,error",
    [
        ("", ["R1"], "non-empty"),
        ("i(R1) = 1e-3", [], "at least one device"),
        ("i(R1) = 1e-3", ["R1", "r1"], "unique"),
        ("i(R1) = nan", ["R1"], "did not contain"),
        ("i(R1) = 1e-3", ["R2"], "did not contain"),
        ("i(R1) = 1e999", ["R1"], "non-finite"),
    ],
)
def test_parse_ngspice_operating_point_branch_currents_rejects_invalid_data(
    console, references, error
):
    from n2s.backend.pcb_vendor_network import parse_ngspice_operating_point_branch_currents

    with pytest.raises(ValueError, match=error):
        parse_ngspice_operating_point_branch_currents(console, references)


def test_vendor_tia_operating_point_current_comparison_reports_tolerances():
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_point_currents

    result = compare_vendor_tia_operating_point_currents(
        {"RFB": 1e-3, "RIN": -2e-3},
        {"rfb": 1.0000005e-3, "rin": -2.0000005e-3},
        absolute_tolerance_a=1e-12,
        relative_tolerance=1e-6,
    )
    assert result["passed"] is True
    assert result["branch_count"] == 2
    assert result["failed_branches"] == []
    assert result["branches"][0]["branch"] == "rfb"


@pytest.mark.parametrize(
    "reference,candidate,error",
    [
        ({"R1": 1e-3}, {"R2": 1e-3}, "inventories differ"),
        ({"R1": float("nan")}, {"R1": 1e-3}, "must be finite"),
        ({"R1": 1e-3, "r1": 1e-3}, {"R1": 1e-3, "r1": 1e-3}, "duplicate branch names"),
        ({}, {}, "at least one branch"),
    ],
)
def test_vendor_tia_operating_point_current_comparison_rejects_invalid_data(
    reference, candidate, error
):
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_point_currents

    with pytest.raises(ValueError, match=error):
        compare_vendor_tia_operating_point_currents(reference, candidate)


def test_vendor_tia_operating_point_current_comparison_rejects_invalid_tolerance():
    from n2s.backend.pcb_vendor_network import compare_vendor_tia_operating_point_currents

    with pytest.raises(ValueError, match="finite and non-negative"):
        compare_vendor_tia_operating_point_currents(
            {"R1": 0.0}, {"R1": 0.0}, absolute_tolerance_a=-1.0
        )


def test_vendor_tia_paired_operating_point_runner_matches_zero_volt_series_source(
    tmp_path
):
    import shutil
    from n2s.backend.pcb_vendor_network import (
        run_vendor_tia_operating_point_comparison,
    )

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for paired operating-point comparison.")
    model = tmp_path / "opamp.lib"
    model.write_text("\n".join([
        ".subckt TESTAMP inp inn vplus vminus out",
        "E1 out 0 inp inn 1e5",
        ".ends TESTAMP",
    ]) + "\n", encoding="utf-8")
    reference = "\n".join([
        f'.include "{model.as_posix()}"',
        "VCC VCC 0 2.5",
        "VEE VEE 0 -2.5",
        "VIN IN 0 DC 0.25",
        "RIN IN SUM 1k",
        "XU 0 SUM VCC VEE OUT TESTAMP",
        "RFB OUT SUM 10k",
        "RLOAD OUT 0 100k",
        ".control",
        "set noaskquit",
        "op",
        "print v(SUM)",
        "print v(OUT)",
        "quit",
        ".endc",
        ".end",
    ]) + "\n"
    candidate = reference.replace(
        "RFB OUT SUM 10k",
        "RFB NFB SUM 10k\nVZERO OUT NFB DC 0",
    )
    result = run_vendor_tia_operating_point_comparison(
        reference, candidate, ["SUM", "OUT"], tmp_path / "paired-op",
        absolute_tolerance_v=1e-8, relative_tolerance=1e-7,
    )
    assert result["simulation_performed"] is True
    assert result["operating_point_match_verified"] is True
    assert result["comparison"]["passed"] is True
    assert result["comparison"]["node_count"] == 2


def test_vendor_tia_paired_operating_point_runner_checks_series_injected_feedback_current(
    tmp_path
):
    import shutil
    from n2s.backend.pcb_vendor_network import run_vendor_tia_operating_point_comparison

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for paired operating-point comparison.")
    model = tmp_path / "series_feedback_amp.lib"
    model.write_text("\n".join([
        ".subckt TESTAMP inp inn vplus vminus out",
        "E1 out 0 inp inn 1e5",
        ".ends TESTAMP",
    ]) + "\n", encoding="utf-8")
    reference = "\n".join([
        f'.include "{model.as_posix()}"',
        "VCC VCC 0 2.5",
        "VEE VEE 0 -2.5",
        "VIN IN 0 DC 0.25",
        "RIN IN SUM 1k",
        "XU 0 SUM VCC VEE OUT TESTAMP",
        "RFB OUT SUM 10k",
        "RLOAD OUT 0 100k",
        ".control",
        "op",
        "quit",
        ".endc",
        ".end",
    ]) + "\n"
    candidate = reference.replace(
        "RFB OUT SUM 10k",
        "RFB NFB SUM 10k\nVZERO OUT NFB DC 0",
    )
    result = run_vendor_tia_operating_point_comparison(
        reference, candidate, ["SUM", "OUT"], tmp_path / "series-paired-op",
        resistor_current_references=["RIN", "RLOAD"],
        voltage_source_current_references=["VZERO"],
        absolute_tolerance_v=1e-8, relative_tolerance=1e-7,
        absolute_current_tolerance_a=1e-12, relative_current_tolerance=1e-7,
    )
    assert result["simulation_performed"] is True
    assert result["comparison"]["passed"] is True
    assert result["current_comparison"]["passed"] is True
    assert result["voltage_source_current_comparison"] is None
    assert result["reference_voltage_source_currents_a"] == {}
    assert result["candidate_only_voltage_source_probes"] == ["VZERO"]
    # The transformed feedback resistor is not part of the paired resistor
    # probe set; its series-branch current is inferred from the inserted
    # zero-volt source, with opposite ngspice reference direction.
    assert result["candidate_only_voltage_source_currents_a"]["VZERO"] == pytest.approx(
        -0.000249975, abs=1e-12
    )
    assert result["candidate_voltage_source_currents_a"]["VZERO"] == pytest.approx(
        result["candidate_only_voltage_source_currents_a"]["VZERO"], abs=1e-12
    )
    assert result["reference_resistor_currents_a"]["RIN"] == pytest.approx(
        result["candidate_resistor_currents_a"]["RIN"], abs=1e-12
    )
    assert result["reference_resistor_currents_a"]["RLOAD"] == pytest.approx(
        result["candidate_resistor_currents_a"]["RLOAD"], abs=1e-12
    )
    assert result["operating_point_match_verified"] is True


def test_vendor_tia_paired_operating_point_runner_compares_resistor_currents(tmp_path):
    import shutil
    from n2s.backend.pcb_vendor_network import run_vendor_tia_operating_point_comparison

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for paired operating-point comparison.")
    model = tmp_path / "resistor_current_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    reference = "\n".join([
        f'.include "{model.as_posix()}"',
        "V1 IN 0 DC 1",
        "R1 IN SUM 1k",
        "RLOAD SUM 0 1k",
        ".control",
        "op",
        "quit",
        ".endc",
        ".end",
    ]) + "\n"
    candidate = reference.replace("R1 IN SUM 1k", "R1 IN SUM 1k")
    result = run_vendor_tia_operating_point_comparison(
        reference, candidate, ["IN", "SUM"], tmp_path / "paired-resistor-op",
        resistor_current_references=["R1", "RLOAD"],
        absolute_tolerance_v=1e-9,
        relative_tolerance=1e-6,
        absolute_current_tolerance_a=1e-12,
        relative_current_tolerance=1e-6,
    )
    assert result["simulation_performed"] is True
    assert result["comparison"]["passed"] is True
    assert result["current_comparison"]["passed"] is True
    assert result["current_comparison"]["branch_count"] == 2
    assert result["reference_resistor_currents_a"]["R1"] == pytest.approx(0.5e-3)
    assert result["reference_resistor_currents_a"]["RLOAD"] == pytest.approx(0.5e-3)
    assert result["candidate_resistor_currents_a"] == pytest.approx(
        result["reference_resistor_currents_a"]
    )
    assert any(
        "positive from the resistor's first listed node to its second"
        in limitation
        for limitation in result["limitations"]
    )
    assert result["operating_point_match_verified"] is True


def test_vendor_tia_paired_operating_point_runner_rejects_reversed_resistor_terminals(tmp_path):
    from n2s.backend.pcb_vendor_network import run_vendor_tia_operating_point_comparison

    deck = "\n".join([
        '.include "unused.lib"',
        "V1 IN 0 DC 1",
        "R1 IN SUM 1k",
        "RLOAD SUM 0 1k",
        ".control",
        "op",
        "quit",
        ".endc",
        ".end",
     ]) + "\n"
    candidate = deck.replace("R1 IN SUM 1k", "R1 SUM IN 1k")
    with pytest.raises(ValueError, match="terminal order differs"):
        run_vendor_tia_operating_point_comparison(
            deck, candidate, ["IN", "SUM"], tmp_path / "reversed-resistor",
            resistor_current_references=["R1"],
        )


def test_vendor_tia_paired_operating_point_runner_rejects_missing_resistor_probe(tmp_path):
    from n2s.backend.pcb_vendor_network import run_vendor_tia_operating_point_comparison

    deck = "\n".join([
        '.include "unused.lib"',
        "V1 IN 0 DC 1",
        "R1 IN 0 1k",
        ".control",
        "op",
        "quit",
        ".endc",
        ".end",
     ]) + "\n"
    with pytest.raises(ValueError, match="does not declare top-level resistor R2"):
        run_vendor_tia_operating_point_comparison(
            deck, deck, ["IN"], tmp_path / "missing-resistor",
            resistor_current_references=["R2"],
        )


def test_vendor_tia_paired_operating_point_runner_rejects_missing_probe_node(
    tmp_path
):
    import shutil
    from n2s.backend.pcb_vendor_network import run_vendor_tia_operating_point_comparison

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for paired operating-point comparison.")
    model = tmp_path / "missing_probe.lib"
    model.write_text("\n".join([
        ".subckt TESTAMP inp inn vplus vminus out",
        ".ends TESTAMP",
    ]) + "\n", encoding="utf-8")
    deck = "\n".join([
        f'.include "{model.as_posix()}"',
        "V1 n1 0 1",
        "R1 n1 0 1k",
        ".control",
        "op",
        "quit",
        ".endc",
        ".end",
    ]) + "\n"
    with pytest.raises(ValueError, match=r"did not contain v\(missing\)"):
        run_vendor_tia_operating_point_comparison(
            deck, deck, ["missing"], tmp_path / "missing-probe"
        )



def test_vendor_tia_series_voltage_injection_preserves_all_feedback_elements_and_dc_path(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_series_voltage_injection_deck,
        validate_vendor_tia_series_voltage_injection_candidate,
    )

    design, routes, network = prototype
    model = tmp_path / "series_injection_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audited = audit_vendor_tia_feedback_topology(deck, report)
    selected = audited["loops"][0]
    generated, result = generate_vendor_tia_series_voltage_injection_deck(
        deck, report, selected["loop_id"], ac_injection_voltage_v=0.25
    )
    devices = {
        line.split()[0].casefold(): line.split()
        for line in generated.splitlines()
        if line.strip() and not line.lstrip().startswith(("*", "."))
        and not line.lstrip().casefold().startswith(("let ", "wrdata "))
    }
    source = "v_tia_series_inj_" + selected["loop_id"].casefold()
    assert source in devices
    assert devices[source][1:5] == [
        result["positive_terminal"], result["injection_node"], "DC", "0"
    ]
    assert devices[source][5:] == ["AC", "0.25"]
    sense_by_branch = {
        item["feedback_reference"].casefold(): item
        for item in result["feedback_sense_sources"]
    }
    for branch in selected["candidate_break_port"]["branches"]:
        tokens = devices[branch["reference"].casefold()]
        sense = sense_by_branch[branch["reference"].casefold()]
        assert sense["sense_node"].casefold() in [tokens[1].casefold(), tokens[2].casefold()]
        assert result["injection_node"].casefold() in [
            devices[sense["reference"].casefold()][1].casefold(),
            devices[sense["reference"].casefold()][2].casefold(),
        ] or result["negative_terminal"].casefold() in [
            devices[sense["reference"].casefold()][1].casefold(),
            devices[sense["reference"].casefold()][2].casefold(),
        ]
    for loop in audited["loops"][1:]:
        for branch in loop["candidate_break_port"]["branches"]:
            assert branch["reference"].casefold() in devices
    expected_current_terms = [
        f"i({sense['reference']})" if sense["current_sign"] == "+"
        else f"-i({sense['reference']})"
        for sense in result["feedback_sense_sources"]
    ]
    expected_current_expression = " + ".join(expected_current_terms)
    assert result["feedback_current_kcl_expression"] == expected_current_expression
    assert f"let tia_series_feedback_current = {expected_current_expression}" in generated
    assert len(result["feedback_sense_sources"]) == len(
        selected["candidate_break_port"]["branches"]
    )
    for sense in result["feedback_sense_sources"]:
        sense_line = next(
            line for line in generated.splitlines()
            if line.strip().casefold().startswith(sense["reference"].casefold() + " ")
        )
        assert sense_line.split()[1:4] == [
            sense["node_a"], sense["node_b"], "DC"
        ]
    assert (
        f"wrdata vendor_tia_series_injection_{selected['loop_id']}_ac.dat "
        "tia_series_injection_voltage tia_series_injection_current tia_series_feedback_current"
    ) in generated
    assert result["all_parallel_feedback_elements_preserved"] is True
    assert result["dc_feedback_connectivity_preserved_by_zero_volt_series_source"] is True
    assert result["simulation_performed"] is False
    assert result["return_ratio_measured"] is False
    assert "wrdata vendor_tia_series_injection_" in generated

    validation = validate_vendor_tia_series_voltage_injection_candidate(
        deck, report, generated, selected["loop_id"]
    )
    assert validation["valid"] is True
    assert validation["relocated_feedback_elements"] == sorted(
        branch["reference"].casefold()
        for branch in selected["candidate_break_port"]["branches"]
    )
    assert validation["non_selected_feedback_elements_preserved"] == 14
    assert validation["all_other_devices_preserved"] is True
    assert validation["dc_feedback_connectivity_structurally_preserved"] is True
    assert validation["operating_point_equivalence_verified"] is False
    assert validation["return_ratio_measured"] is False




def test_vendor_tia_series_voltage_injection_validator_rejects_modified_other_device(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_series_voltage_injection_deck,
        validate_vendor_tia_series_voltage_injection_candidate,
    )

    design, routes, network = prototype
    model = tmp_path / "series_injection_tamper_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop_id = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["loop_id"]
    generated, _ = generate_vendor_tia_series_voltage_injection_deck(
        deck, report, loop_id
    )
    load_line = next(
        line for line in generated.splitlines()
        if line.strip().casefold().startswith("r_load_p_0 ")
    )
    tokens = load_line.split()
    tokens[-1] = str(float(tokens[-1]) * 1.01)
    mutated = generated.replace(load_line, " ".join(tokens), 1)

    with pytest.raises(ValueError, match="Non-selected device R_LOAD_P_0 changed"):
        validate_vendor_tia_series_voltage_injection_candidate(
            deck, report, mutated, loop_id
        )



@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda deck: deck.replace("R_FB_P_0 ", "R_FB_P_0 extra_node ", 1),
         "Feedback resistor endpoints do not match loop"),
        (lambda deck: deck.replace(".control", "+ unsupported continuation\n.control", 1),
         "Unsupported SPICE continuation"),
        (lambda deck: deck.replace(".control", ".param HIDDEN=1\n.control", 1),
         "Unsupported SPICE directive"),
    ],
)
def test_vendor_tia_series_voltage_injection_rejects_ambiguous_topology_edits(
    prototype, tmp_path, mutation, error
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_series_voltage_injection_deck,
    )

    design, routes, network = prototype
    model = tmp_path / "series_injection_invalid_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop_id = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["loop_id"]
    with pytest.raises(ValueError, match=error):
        generate_vendor_tia_series_voltage_injection_deck(
            mutation(deck), report, loop_id
        )


def test_vendor_tia_series_voltage_injection_rejects_generated_node_collision(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_series_voltage_injection_deck,
    )

    design, routes, network = prototype
    model = tmp_path / "series_injection_node_collision_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop_id = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]["loop_id"]
    generated_node = f"N_TIA_SERIES_INJ_{loop_id}"
    mutated = deck.replace(".control", f"R_COLLIDE {generated_node} 0 1k\n.control", 1)
    with pytest.raises(ValueError, match="node collides"):
        generate_vendor_tia_series_voltage_injection_deck(mutated, report, loop_id)


def test_vendor_tia_voltage_injection_candidate_validator_checks_full_structure(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
        validate_vendor_tia_voltage_injection_candidate,
    )
    design, routes, network = prototype
    model = tmp_path / "candidate_validate_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    selected = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]
    candidate, generated = generate_vendor_tia_voltage_injection_cut_deck(
        deck, report, selected["loop_id"], dc_restoration_resistance_ohm=2e9,
        ac_injection_voltage_v=0.25,
    )
    result = validate_vendor_tia_voltage_injection_candidate(
        deck, report, candidate, selected["loop_id"]
    )
    assert result["valid"] is True
    assert result["selected_feedback_elements_removed"] == sorted(
        branch["reference"].casefold()
        for branch in selected["candidate_break_port"]["branches"]
    )
    assert result["non_selected_feedback_elements_preserved"] == 14
    assert result["injection_source"]["orientation_matches_audit"] is True
    assert result["injection_source"]["dc_voltage_v"] == 0.0
    assert result["injection_source"]["ac_voltage_v"] == pytest.approx(0.25)
    assert result["dc_restoration"]["resistance_ohm"] == pytest.approx(2e9)
    assert result["operating_point_equivalence_verified"] is False
    assert result["non_injected_loop_termination_adequacy_verified"] is False
    assert result["return_ratio_measured"] is False


def test_vendor_tia_voltage_injection_candidate_validator_rejects_changed_non_feedback_device(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
        validate_vendor_tia_voltage_injection_candidate,
    )
    design, routes, network = prototype
    model = tmp_path / "candidate_changed_load_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]
    candidate, _ = generate_vendor_tia_voltage_injection_cut_deck(deck, report, loop["loop_id"])
    device_line = next(
        line for line in candidate.splitlines()
        if line.strip().casefold().startswith("r_load_")
    )
    mutated = candidate.replace(device_line, device_line.replace(device_line.split()[-1], "101k"), 1)
    with pytest.raises(ValueError, match="Non-selected device .* changed or is missing"):
        validate_vendor_tia_voltage_injection_candidate(
            deck, report, mutated, loop["loop_id"]
        )


def test_vendor_tia_voltage_injection_candidate_validator_rejects_unexpected_added_device(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
        validate_vendor_tia_voltage_injection_candidate,
    )
    design, routes, network = prototype
    model = tmp_path / "candidate_added_device_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]
    candidate, _ = generate_vendor_tia_voltage_injection_cut_deck(deck, report, loop["loop_id"])
    mutated = candidate.replace(".control", "R_UNEXPECTED OUT 0 1k\n.control", 1)
    with pytest.raises(ValueError, match="unexpected added devices"):
        validate_vendor_tia_voltage_injection_candidate(
            deck, report, mutated, loop["loop_id"]
        )


@pytest.mark.parametrize(
    "mutation",
    [
        lambda deck: deck.replace(".option numdgt=12", ".option numdgt=11", 1),
        lambda deck: deck.replace(
            "set noaskquit", "set noaskquit\nprint v(OUT_DIFF_0)", 1
        ),
    ],
)
def test_vendor_tia_voltage_injection_candidate_validator_rejects_changed_non_device_structure(
    prototype, tmp_path, mutation
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
        validate_vendor_tia_voltage_injection_candidate,
    )

    design, routes, network = prototype
    model = tmp_path / "candidate_changed_structure_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loop = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]
    candidate, _ = generate_vendor_tia_voltage_injection_cut_deck(
        deck, report, loop["loop_id"]
    )
    mutated = mutation(candidate)
    assert mutated != candidate
    with pytest.raises(ValueError, match="non-device structure"):
        validate_vendor_tia_voltage_injection_candidate(
            deck, report, mutated, loop["loop_id"]
        )




def test_vendor_tia_voltage_injection_candidate_validator_rejects_changed_other_port(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
        validate_vendor_tia_voltage_injection_candidate,
    )
    design, routes, network = prototype
    model = tmp_path / "candidate_changed_other_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    loops = audit_vendor_tia_feedback_topology(deck, report)["loops"]
    selected = loops[0]
    candidate, _ = generate_vendor_tia_voltage_injection_cut_deck(
        deck, report, selected["loop_id"]
    )
    other_ref = loops[1]["candidate_break_port"]["branches"][0]["reference"]
    mutated = candidate.replace(
        next(line for line in candidate.splitlines() if line.split() and line.split()[0] == other_ref),
        f"{other_ref} WRONG_NODE 0 123",
        1,
    )
    with pytest.raises(ValueError, match="changed or is missing"):
        validate_vendor_tia_voltage_injection_candidate(
            deck, report, mutated, selected["loop_id"]
        )


def test_vendor_tia_voltage_injection_cut_deck_removes_only_selected_parallel_feedback_port(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
    )

    design, routes, network = prototype
    model = tmp_path / "voltage_cut_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    audit = audit_vendor_tia_feedback_topology(deck, report)
    selected = audit["loops"][0]
    generated, result = generate_vendor_tia_voltage_injection_cut_deck(
        deck, report, selected["loop_id"], dc_restoration_resistance_ohm=2e9,
        ac_injection_voltage_v=0.5,
    )

    selected_refs = {
        branch["reference"].casefold()
        for branch in selected["candidate_break_port"]["branches"]
    }
    original_lines = deck.splitlines()
    generated_lines = generated.splitlines()
    generated_devices = {
        line.split()[0].casefold(): line.split()
        for line in generated_lines
        if line.strip() and not line.lstrip().startswith(("*", "."))
        and not line.lstrip().casefold().startswith(("let ", "wrdata "))
    }
    assert selected_refs.isdisjoint(generated_devices)
    assert result["interrupted_element_references"] == [
        branch["reference"] for branch in selected["candidate_break_port"]["branches"]
    ]
    assert generated_devices["r_tia_dc_restore_" + selected["loop_id"].casefold()][1:3] == [
        result["positive_terminal"], result["negative_terminal"]
    ]
    assert generated_devices["v_tia_inj_" + selected["loop_id"].casefold()][1:3] == [
        result["positive_terminal"], result["negative_terminal"]
    ]
    assert generated_devices["v_tia_inj_" + selected["loop_id"].casefold()][3:] == [
        "DC", "0", "AC", "0.5"
    ]
    for loop in audit["loops"][1:]:
        for branch in loop["candidate_break_port"]["branches"]:
            assert branch["reference"].casefold() in generated_devices
    assert result["remaining_feedback_ports_unchanged"] is True
    assert result["simulation_performed"] is False
    assert result["return_ratio_measured"] is False
    assert result["all_loops_nulled_base_stability"] == "not_verified"
    assert "wrdata vendor_tia_voltage_injection_" in generated
    assert len(generated_lines) > len(original_lines) - len(selected_refs)


@pytest.mark.parametrize(
    "loop_id,restoration,amplitude,error",
    [
        ("NOT_A_LOOP", 1e9, 1.0, "does not identify"),
        ("P_0", 0.0, 1.0, "must be positive"),
        ("P_0", 1e9, float("nan"), "must be a finite"),
        ("../P_0", 1e9, 1.0, "simple audited loop identifier"),
    ],
)
def test_vendor_tia_voltage_injection_cut_deck_rejects_invalid_inputs(
    prototype, tmp_path, loop_id, restoration, amplitude, error
):
    from n2s.backend.pcb_vendor_network import generate_vendor_tia_voltage_injection_cut_deck

    design, routes, network = prototype
    model = tmp_path / "voltage_cut_invalid_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    with pytest.raises(ValueError, match=error):
        generate_vendor_tia_voltage_injection_cut_deck(
            deck, report, loop_id,
            dc_restoration_resistance_ohm=restoration,
            ac_injection_voltage_v=amplitude,
        )


@pytest.mark.parametrize(
    "mutation,error",
    [
        (lambda deck: deck.replace(".endc", "", 1), "Unterminated SPICE .control block"),
        (lambda deck: deck.replace(".endc", ".endc\n.endc", 1), "SPICE .endc without .control"),
        (lambda deck: deck.replace(".control", ".control\n.control", 1), "Nested SPICE .control block"),
        (lambda deck: deck.replace(".control", ".endc\n.control", 1), "SPICE .endc without .control"),
    ],
)
def test_vendor_tia_voltage_injection_cut_deck_rejects_unbalanced_control_blocks(
    prototype, tmp_path, mutation, error
):
    from n2s.backend.pcb_vendor_network import generate_vendor_tia_voltage_injection_cut_deck

    design, routes, network = prototype
    model = tmp_path / "voltage_cut_control_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    with pytest.raises(ValueError, match=error):
        generate_vendor_tia_voltage_injection_cut_deck(
            mutation(deck), report, "P_0"
        )



def test_vendor_tia_voltage_injection_cut_deck_rejects_generated_reference_collisions(
    prototype, tmp_path
):
    from n2s.backend.pcb_vendor_network import (
        audit_vendor_tia_feedback_topology,
        generate_vendor_tia_voltage_injection_cut_deck,
    )

    design, routes, network = prototype
    model = tmp_path / "voltage_cut_collision_amp.lib"
    model.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
        design, network, routes, np.ones(4), str(model), "TESTAMP"
    )
    selected = audit_vendor_tia_feedback_topology(deck, report)["loops"][0]
    loop_id = selected["loop_id"]
    collisions = [
        (f"V_TIA_INJ_{loop_id}", "V"),
        (f"R_TIA_DC_RESTORE_{loop_id}", "R"),
    ]
    for reference, prefix in collisions:
        mutated = deck.replace(
            ".control",
            f"{reference} extra_a extra_b 1k\n.control",
            1,
        )
        with pytest.raises(ValueError, match="collides with an existing device"):
            generate_vendor_tia_voltage_injection_cut_deck(
                mutated, report, loop_id
            )


@pytest.mark.skipif(
    __import__("shutil").which("ngspice") is None,
    reason="ngspice is not installed",
)
def test_ngspice_series_injection_port_reference_calibrates_voltage_and_current_sign(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_series_injection_port_reference_decks,
        run_series_injection_port_reference_analysis,
    )

    reference = generate_series_injection_port_reference_decks(
        resistance_ohm=2.2e3,
        capacitance_f=470e-12,
        injection_voltage_v=0.2,
        start_frequency_hz=10.0,
        stop_frequency_hz=1e6,
        points_per_decade=30,
    )
    result = run_series_injection_port_reference_analysis(
        reference, tmp_path / "series_injection_port_reference"
    )
    assert result["schema"] == "n2s.series-injection-port-reference-analysis/v1"
    assert result["simulation_performed"] is True
    assert result["validation"]["passed"] is True
    assert result["validation"]["both_source_orientations_verified"] is True
    assert result["validation"]["source_current_sign_convention_calibrated"] is True
    assert result["validation"]["return_ratio_extracted"] is False
    assert [item["orientation"] for item in result["orientation_runs"]] == [
        "forward", "reversed"
    ]
    assert all(item["source_voltage_polarity_verified"] for item in result["orientation_runs"])
    assert all(
        item["source_current_sign_and_complex_phasor_verified"]
        for item in result["orientation_runs"]
    )
    assert max(
        item["maximum_source_current_absolute_error_a"]
        for item in result["orientation_runs"]
    ) < 1e-8
    assert (
        tmp_path / "series_injection_port_reference"
        / "series_injection_port_reference_report.json"
    ).is_file()


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"resistance_ohm": 0.0}, "must be positive"),
        ({"capacitance_f": -1.0}, "must be positive"),
        ({"injection_voltage_v": float("nan")}, "must be finite"),
        ({"stop_frequency_hz": 10.0}, "positive and increasing"),
        ({"points_per_decade": 1}, "at least 10"),
    ],
)
def test_generate_series_injection_port_reference_decks_rejects_invalid_inputs(kwargs,error):
    from n2s.backend.pcb_frontend import generate_series_injection_port_reference_decks

    with pytest.raises(ValueError, match=error):
        generate_series_injection_port_reference_decks(**kwargs)

