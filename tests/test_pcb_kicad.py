import numpy as np
import pytest

from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_kicad import _polyline_copper_polygon, build_kicad_pcb, write_kicad_pcb
from n2s.backend.pcb_route import build_resistor_routes


WEIGHTS = np.array(
    [[1.0, -0.5, 0.25, 0.0],
     [-0.25, 0.75, 0.0, -1.0],
     [0.5, 0.125, -0.75, 0.25],
     [0.0, -0.5, 1.0, -0.25]],
    dtype=np.float64,
)


def _reports():
    routes = build_resistor_routes(encode_fixed_weight_matrix(WEIGHTS))
    buses = build_bus_routes(routes)
    return routes, buses


def _assert_balanced_sexpressions(source):
    depth = 0
    quoted = False
    escaped = False
    for char in source:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            assert depth >= 0
    assert not quoted
    assert depth == 0



def test_copper_polygon_ignores_consecutive_duplicate_route_points():
    route = [[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [4.0, 1.0], [0.0, 1.0]]
    normalized = [[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [0.0, 1.0]]
    assert _polyline_copper_polygon(route, 0.5) == _polyline_copper_polygon(normalized, 0.5)


def test_kicad_export_contains_four_layer_board_and_all_copper_geometry():
    routes, buses = _reports()
    board, report = build_kicad_pcb(routes, buses)

    assert board.startswith('(kicad_pcb (version 20240108) (generator "n2s")')
    assert '(net 1 "COPPER_MATRIX")' in board
    assert all(f'"{layer}" signal' in board for layer in ("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    assert board.count('(footprint "N2S:Endpoint_TH"') == 64
    assert board.count('(pad "1" thru_hole circle') == 64
    assert board.count("(segment ") == report["track_segment_count"]
    assert report["footprint_count"] == 64
    assert report["plated_through_hole_endpoint_count"] == 64
    assert report["separate_via_primitive_count"] == 0
    assert report["net_count"] == 1
    assert report["stackup"]["copper_thickness_um"] == 35.0
    assert report["stackup"]["dielectric_layers_mm"] == [0.2, 1.06, 0.2]
    assert '(layer "F.Cu" 0 (type "copper") (thickness 0.035))' in board
    assert report["resistor_track_segment_count"] > 0
    assert report["bus_track_segment_count"] == 76
    assert report["validation"]["all_route_and_bus_geometry_checks_passed"]
    assert report["validation"]["inter_route_resistor_track_clearance_passed"]
    assert report["validation"]["resistor_track_to_foreign_endpoint_pad_clearance_passed"]
    assert report["resistor_copper_clearances"]["minimum_inter_route_resistor_track_edge_clearance_mm"] >= 0.15
    assert report["resistor_copper_clearances"]["minimum_resistor_track_to_foreign_pad_edge_clearance_mm"] >= 0.20
    assert report["validation"]["board_outline_is_closed"]
    _assert_balanced_sexpressions(board)



def test_electrical_net_tie_board_preserves_logical_nets_and_embeds_resistors():
    routes, buses = _reports()
    board, report = build_kicad_pcb(routes, buses, electrical_net_ties=True)

    assert report["schema"] == "n2s.kicad-copper-board/v2"
    assert report["net_count"] == 12
    assert report["footprint_count"] == 32
    assert report["resistor_net_tie_count"] == 32
    assert report["plated_through_hole_endpoint_count"] == 64
    assert report["resistor_track_segment_count"] == 0
    assert report["resistor_copper_polygon_count"] == 32
    assert report["bus_track_segment_count"] == 76
    assert report["track_segment_count"] == 76
    assert board.count('(footprint "N2S:CopperResistor_NetTie_') == 32
    assert board.count('(net_tie_pad_groups "1,2")') == 32
    assert board.count('(fp_poly (pts ') == 32
    assert board.count('(pad "1" thru_hole circle') == 32
    assert board.count('(pad "2" thru_hole circle') == 32
    assert '(net 1 "VIN_0")' in board
    assert '(net 5 "SUM_P_0")' in board or any(f'(net {i} "SUM_P_0")' in board for i in range(1, 13))
    assert '(net 12 "SUM_N_3")' in board or any(f'(net {i} "SUM_N_3")' in board for i in range(1, 13))
    assert '(net 1 "COPPER_MATRIX")' not in board
    assert report["validation"]["all_tracks_assigned_to_logical_nets"]
    assert all(f'(net {i} "' in board for i in range(1, 13))
    assert '(segment ' in board and '(net 1)' in board
    assert "finite distributed resistance remains defined by SPICE" in report["connectivity_model"]
    _assert_balanced_sexpressions(board)


def test_electrical_net_tie_writer_emits_all_matching_library_footprints(tmp_path):
    routes, buses = _reports()
    report = write_kicad_pcb(
        routes, buses, tmp_path / "crossbar_electrical.kicad_pcb",
        electrical_net_ties=True,
    )
    library_dir = tmp_path / "N2S.pretty"
    footprints = sorted(library_dir.glob("CopperResistor_NetTie_*.kicad_mod"))
    assert len(footprints) == 32
    assert report["net_tie_footprint_library_count"] == 32
    assert all("(net_tie_pad_groups \"1,2\")" in path.read_text() for path in footprints)
    assert all("(fp_poly (pts " in path.read_text() for path in footprints)


def test_kicad_export_rejects_failed_bus_clearance():
    routes, buses = _reports()
    buses["validation"]["through_via_clearance_to_other_net_tracks"] = False
    with pytest.raises(ValueError, match="Bus route geometry"):
        build_kicad_pcb(routes, buses)


def test_kicad_writer_emits_board_and_report(tmp_path):
    routes, buses = _reports()
    report = write_kicad_pcb(routes, buses, tmp_path / "crossbar.kicad_pcb")

    board_path = tmp_path / "crossbar.kicad_pcb"
    report_path = tmp_path / "kicad_board_report.json"
    footprint_path = tmp_path / "N2S.pretty" / "Endpoint_TH.kicad_mod"
    footprint_table_path = tmp_path / "fp-lib-table"
    project_path = tmp_path / "crossbar.kicad_pro"
    assert board_path.exists()
    assert report_path.exists()
    assert footprint_path.exists()
    assert footprint_table_path.exists()
    assert project_path.exists()
    assert report["footprint_library"] == "N2S.pretty/Endpoint_TH.kicad_mod"
    assert report["board_file"] == "crossbar.kicad_pcb"
    assert report["board_file_bytes"] == board_path.stat().st_size
