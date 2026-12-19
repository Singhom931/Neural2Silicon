"""Tests for STEP solid and surface inventory inspection."""
import importlib.util
from pathlib import Path

import pytest


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "inspect_q3d_step_geometry.py"
    spec = importlib.util.spec_from_file_location("inspect_q3d_step_geometry", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


inspect_step_solids = _load().inspect_step_solids


def _write_step(path: Path, include_solid=True):
    solid_entities = ""
    if include_solid:
        solid_entities = (
            "#1=MANIFOLD_SOLID_BREP('',#2);\n"
            "#2=CLOSED_SHELL('',(#3));\n"
            "#3=ADVANCED_FACE('',(),#4,.T.);\n"
            "#4=CYLINDRICAL_SURFACE('',#5,0.2);\n"
            "#5=AXIS2_PLACEMENT_3D('',#6,#7,#8);\n"
            "#6=CARTESIAN_POINT('',(1.0,2.0,0.035));\n"
            "#7=DIRECTION('',(0.0,0.0,1.0));\n"
            "#8=DIRECTION('',(1.0,0.0,0.0));\n"
        )
    path.write_text(
        "ISO-10303-21;\nHEADER;\nDATA;\n"
        + solid_entities
        + "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    return path


def test_inspect_step_solids_reports_solid_and_referenced_surface_types(tmp_path):
    path = _write_step(tmp_path / "geometry.step")
    report = inspect_step_solids(path)
    assert report["schema"] == "n2s.q3d-step-solid-inspection/v1"
    assert report["solid_count"] == 1
    assert report["referenced_surface_type_counts"]["CYLINDRICAL_SURFACE"] == 1
    assert report["referenced_z_coordinate_values_mm"] == [0.035]
    assert report["solid_records"][0]["entity_id"] == 1


def test_inspect_step_solids_follows_nested_axis_placement_to_origin(tmp_path):
    path = tmp_path / "nested-placement.step"
    path.write_text(
        "ISO-10303-21;\nHEADER;\nDATA;\n"
        "#1=MANIFOLD_SOLID_BREP('',#2);\n"
        "#2=CLOSED_SHELL('',(#3));\n"
        "#3=ADVANCED_FACE('',(),#4,.T.);\n"
        "#4=CYLINDRICAL_SURFACE('',#5,0.2);\n"
        "#5=AXIS2_PLACEMENT_3D('',#6,#7,#8);\n"
        "#6=CARTESIAN_POINT('',(1.0,2.0,0.035));\n"
        "#7=DIRECTION('',(0.0,0.0,1.0));\n"
        "#8=DIRECTION('',(1.0,0.0,0.0));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    report = inspect_step_solids(path)
    assert report["referenced_z_coordinate_values_mm"] == [0.035]


def test_step_entity_parser_handles_nested_arguments_and_escaped_quotes():
    parser = _load()._parse_step_entities
    parsed = parser(
        "DATA;\n"
        "#10=DESCRIPTIVE_REPRESENTATION_ITEM('a string with (parentheses) and ''quotes''',#11);\n"
        "#11=CARTESIAN_POINT('',(1.0,2.0,0.035));\n"
        "ENDSEC;"
    )
    assert parsed[10][0] == "DESCRIPTIVE_REPRESENTATION_ITEM"
    assert "parentheses" in parsed[10][1]
    assert parsed[11] == ("CARTESIAN_POINT", "'',(1.0,2.0,0.035)")


def test_step_entity_parser_rejects_unterminated_entity():
    parser = _load()._parse_step_entities
    with pytest.raises(ValueError, match="Unterminated STEP entity"):
        parser("DATA;\n#1=CARTESIAN_POINT('',(1.0,2.0,0.035);")


def test_inspect_step_solids_reports_all_model_z_coordinates(tmp_path):
    path = tmp_path / "z-envelope.step"
    path.write_text(
        "ISO-10303-21;\nDATA;\n"
        "#1=MANIFOLD_SOLID_BREP('',#2);\n"
        "#2=CLOSED_SHELL('',(#3));\n"
        "#3=ADVANCED_FACE('',(),#4,.T.);\n"
        "#4=PLANE('',#5);\n"
        "#5=AXIS2_PLACEMENT_3D('',#6,#7,#8);\n"
        "#6=CARTESIAN_POINT('',(0.0,0.0,0.035));\n"
        "#7=DIRECTION('',(0.0,0.0,1.0));\n"
        "#8=DIRECTION('',(1.0,0.0,0.0));\n"
        "#9=CARTESIAN_POINT('',(1.0,1.0,1.565));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )
    report = inspect_step_solids(path)
    assert report["solid_z_coordinate_values_mm"] == [0.035, 1.565]
    assert report["referenced_z_coordinate_values_mm"] == [0.035]


def test_product_inventory_maps_step_products_to_direct_solids():
    inventory = _load()._product_shape_inventory
    entities = {
        10: ("PRODUCT", "'crossbar_copper','crossbar_copper','',(#11)"),
        20: ("PRODUCT_DEFINITION_FORMATION", "'','',#10"),
        21: ("PRODUCT_DEFINITION", "'design','',#20,#22"),
        23: ("PRODUCT_DEFINITION_SHAPE", "'','',#21"),
        24: ("SHAPE_DEFINITION_REPRESENTATION", "#23,#25"),
        25: ("SHAPE_REPRESENTATION", "'',(#26,#27,#28),#29"),
        26: ("AXIS2_PLACEMENT_3D", "'',#30,#31,#32"),
        27: ("MANIFOLD_SOLID_BREP", "'',#40"),
        28: ("MANIFOLD_SOLID_BREP", "'',#41"),
    }
    report = inventory(entities)
    assert len(report) == 1
    assert report[0]["product_name"] == "crossbar_copper"
    assert report[0]["representation_type"] == "SHAPE_REPRESENTATION"
    assert report[0]["solid_count"] == 2
    assert report[0]["solid_entity_ids"] == [27, 28]


def test_solid_point_envelope_follows_reachable_vertex_graph():
    bounding_box = _load()._solid_reachable_point_envelope
    entities = {
        1: ("CLOSED_SHELL", "'',(#2)"),
        2: ("ADVANCED_FACE", "'',(#3),#4,.T."),
        3: ("FACE_BOUND", "'',#5,.T."),
        4: ("PLANE", "'',#6"),
        5: ("EDGE_LOOP", "'',(#7)"),
        6: ("AXIS2_PLACEMENT_3D", "'',#8,#9,#10"),
        7: ("ORIENTED_EDGE", "'',*,*,#11,.T."),
        8: ("CARTESIAN_POINT", "'',(1.0,2.0,0.0)"),
        9: ("DIRECTION", "'',(0.0,0.0,1.0)"),
        10: ("DIRECTION", "'',(1.0,0.0,0.0)"),
        11: ("EDGE_CURVE", "'',#12,#13,#4,.T."),
        12: ("VERTEX_POINT", "'',#14"),
        13: ("VERTEX_POINT", "'',#15"),
    }
    points = {14: (1.0, 2.0, 0.0), 15: (3.0, 4.0, 0.035), 8: (2.0, 3.0, 0.0175)}
    box = bounding_box(1, entities, points)
    assert box["x_min_mm"] == 1.0
    assert box["x_max_mm"] == 3.0
    assert box["y_min_mm"] == 2.0
    assert box["y_max_mm"] == 4.0
    assert box["z_min_mm"] == 0.0
    assert box["z_max_mm"] == 0.035
    assert box["reachable_point_count"] == 3


def test_solid_topology_vertex_envelope_ignores_surface_placement_points():
    inspector = _load()
    entities = {
        1: ("CLOSED_SHELL", "'',(#2)"),
        2: ("ADVANCED_FACE", "'',(#3),#4,.T."),
        3: ("FACE_BOUND", "'',#5,.T."),
        4: ("PLANE", "'',#6"),
        5: ("EDGE_LOOP", "'',(#7)"),
        6: ("AXIS2_PLACEMENT_3D", "'',#8,#9,#10"),
        7: ("ORIENTED_EDGE", "'',*,*,#11,.T."),
        8: ("CARTESIAN_POINT", "'',(100.0,100.0,0.0)"),
        9: ("DIRECTION", "'',(0.0,0.0,1.0)"),
        10: ("DIRECTION", "'',(1.0,0.0,0.0)"),
        11: ("EDGE_CURVE", "'',#12,#13,#4,.T."),
        12: ("VERTEX_POINT", "'',#14"),
        13: ("VERTEX_POINT", "'',#15"),
    }
    points = {14: (1.0, 2.0, 0.0), 15: (3.0, 4.0, 0.035), 8: (100.0, 100.0, 0.0)}
    envelope = inspector._solid_topology_vertex_envelope(1, entities, points)
    assert envelope["x_min_mm"] == 1.0
    assert envelope["x_max_mm"] == 3.0
    assert envelope["y_min_mm"] == 2.0
    assert envelope["y_max_mm"] == 4.0
    assert envelope["vertex_point_count"] == 2


def test_front_copper_solids_map_uniquely_to_resistor_routes():
    inspector = _load()
    products = [{"product_name": "crossbar_copper", "solid_entity_ids": [101, 102]}]
    records = [
        {
            "entity_id": 101,
            "referenced_z_coordinates_mm": [1.53, 1.565],
            "topology_vertex_envelope_mm": {
                "x_min_mm": 0.0, "x_max_mm": 10.0,
                "y_min_mm": -10.0, "y_max_mm": 0.0,
            },
        },
        {
            "entity_id": 102,
            "referenced_z_coordinates_mm": [1.53, 1.565],
            "topology_vertex_envelope_mm": {
                "x_min_mm": 20.0, "x_max_mm": 30.0,
                "y_min_mm": -10.0, "y_max_mm": 0.0,
            },
        },
    ]
    manifest = {
        "schema": "n2s.pcb-copper-centerline-routes/v2",
        "routes": [
            {
                "route_id": "R0_C0_P", "layer": "F.Cu", "trace_width_mm": 2.0,
                "points_mm": [[1.0, 1.0], [9.0, 9.0]],
                "measured_centerline_length_mm": 11.3,
            },
            {
                "route_id": "R0_C1_P", "layer": "F.Cu", "trace_width_mm": 2.0,
                "points_mm": [[21.0, 1.0], [29.0, 9.0]],
                "measured_centerline_length_mm": 11.3,
            },
        ],
    }
    report = inspector._match_front_copper_solids_to_routes(
        products, records, manifest, "a" * 64
    )
    assert report["status"] == "unique_geometric_matches"
    assert report["matched_route_count"] == 2
    assert report["unique_solid_count"] == 2
    assert {item["route_id"]: item["solid_entity_id"] for item in report["matches"]} == {
        "R0_C0_P": 101, "R0_C1_P": 102,
    }


def test_front_copper_route_mapping_rejects_ambiguous_or_out_of_tolerance_match():
    inspector = _load()
    products = [{"product_name": "crossbar_copper", "solid_entity_ids": [101, 102]}]
    records = [
        {
            "entity_id": solid_id,
            "referenced_z_coordinates_mm": [1.53, 1.565],
            "topology_vertex_envelope_mm": {
                "x_min_mm": 0.0, "x_max_mm": 10.0,
                "y_min_mm": -10.0, "y_max_mm": 0.0,
            },
        }
        for solid_id in (101, 102)
    ]
    manifest = {
        "schema": "n2s.pcb-copper-centerline-routes/v2",
        "routes": [{
            "route_id": "R0_C0_P", "layer": "F.Cu", "trace_width_mm": 2.0,
            "points_mm": [[1.0, 1.0], [9.0, 9.0]],
        }],
    }
    with pytest.raises(ValueError, match="ambiguous"):
        inspector._match_front_copper_solids_to_routes(
            products, records, manifest, "b" * 64,
            minimum_runner_up_margin_mm=0.01,
        )


def test_bus_net_groups_map_to_unique_step_copper_solids():
    inspector = _load()
    z_by_layer = {
        "B.Cu": [-0.035, 0.0],
        "In1.Cu": [1.295, 1.33],
        "In2.Cu": [0.2, 0.235],
    }
    products = [{
        "product_name": "crossbar_copper",
        "solid_entity_ids": [101, 102, 103, 104, 105, 106],
    }]
    records = []
    segments = []
    solid_id = 101
    for layer_index, (layer, z_signature) in enumerate(z_by_layer.items()):
        for net_index in range(2):
            x0 = layer_index * 100.0 + net_index * 20.0
            y0 = 10.0 + layer_index * 30.0
            expected = {
                "x_min_mm": x0 - 0.15,
                "x_max_mm": x0 + 10.15,
                "y_min_mm": -(y0 + 0.15),
                "y_max_mm": -(y0 - 0.15),
            }
            records.append({
                "entity_id": solid_id,
                "referenced_z_coordinates_mm": z_signature,
                "topology_vertex_envelope_mm": expected,
            })
            segments.append({
                "segment_id": f"{layer}_NET_{net_index}_SEG",
                "net": f"{layer}_NET_{net_index}",
                "layer": layer,
                "role": "branch",
                "width_mm": 0.3,
                "start_mm": [x0, y0],
                "end_mm": [x0 + 10.0, y0],
            })
            solid_id += 1
    report = inspector._match_bus_net_groups_to_step_solids(
        products,
        records,
        {"schema": "n2s.pcb-copper-bus-routes/v1", "segments": segments},
        "c" * 64,
    )
    assert report["status"] == "unique_net_group_geometric_matches"
    assert report["net_group_count"] == 6
    assert report["matched_net_group_count"] == 6
    assert report["unique_solid_count"] == 6
    assert len({item["solid_entity_id"] for item in report["matches"]}) == 6


def test_bus_net_group_mapping_rejects_ambiguous_solid_candidates():
    inspector = _load()
    products = [{"product_name": "crossbar_copper", "solid_entity_ids": [101, 102]}]
    records = [
        {
            "entity_id": solid_id,
            "referenced_z_coordinates_mm": [-0.035, 0.0],
            "topology_vertex_envelope_mm": {
                "x_min_mm": -0.15, "x_max_mm": 10.15,
                "y_min_mm": -10.15, "y_max_mm": -9.85,
            },
        }
        for solid_id in (101, 102)
    ]
    manifest = {
        "schema": "n2s.pcb-copper-bus-routes/v1",
        "segments": [{
            "segment_id": "VIN_0_BRANCH",
            "net": "VIN_0",
            "layer": "B.Cu",
            "role": "branch",
            "width_mm": 0.3,
            "start_mm": [0.0, 10.0],
            "end_mm": [10.0, 10.0],
        }],
    }
    with pytest.raises(ValueError, match="ambiguous"):
        inspector._match_bus_net_groups_to_step_solids(
            products, records, manifest, "d" * 64,
            minimum_runner_up_margin_mm=0.01,
        )


def test_endpoint_pad_centres_match_vertex_clusters():
    inspector = _load()
    products = [{"product_name": "crossbar_pad", "solid_entity_ids": [201, 202, 203, 204, 205]}]
    signatures = [[-0.046, -0.04, 1.57], [-0.046, 1.53, 1.57], [-0.046, -0.04, 0.0], [-0.046, 1.295, 1.33], [-0.046, 0.2, 0.235]]
    records = [{"entity_id": solid_id, "referenced_z_coordinates_mm": signature, "topology_vertex_envelope_mm": {}, "topology_vertex_points_mm": [[10.0 + i * 0.001, -20.0 + i * 0.001, 0.0], [10.5, -20.5, 0.0]]} for i, (solid_id, signature) in enumerate(zip(range(201, 206), signatures))]
    routes = {"schema": "n2s.pcb-copper-centerline-routes/v2", "routes": [{"route_id": "R0", "terminals": [{"pad_id": "PAD_0", "center_mm": [10.0, 20.0]}]}]}
    vias = {"schema": "n2s.pcb-copper-bus-routes/v1", "vias": [{"pad_id": "PAD_0", "via_id": "VIA_PAD_0", "route_id": "R0", "net": "VIN_0", "center_mm": [10.0, 20.0], "diameter_mm": 1.0, "drill_mm": 0.3}]}
    report = inspector._match_endpoint_centres_to_pad_product(products, records, routes, vias)
    assert report["status"] == "all_endpoint_centres_have_pad_product_clusters"
    assert report["endpoint_count"] == 1
    assert report["matched_pad_solid_count"] == 5
    assert report["unassociated_pad_solid_entity_ids"] == []


def test_endpoint_pad_cluster_rejects_missing_pad_solids():
    inspector = _load()
    products = [{"product_name": "crossbar_pad", "solid_entity_ids": [201]}]
    routes = {"schema": "n2s.pcb-copper-centerline-routes/v2", "routes": [{"route_id": "R0", "terminals": [{"pad_id": "PAD_0", "center_mm": [10.0, 20.0]}]}]}
    vias = {"schema": "n2s.pcb-copper-bus-routes/v1", "vias": [{"pad_id": "PAD_0", "via_id": "VIA_PAD_0", "route_id": "R0", "net": "VIN_0", "center_mm": [10.0, 20.0], "diameter_mm": 1.0, "drill_mm": 0.3}]}
    records = [{"entity_id": 201, "referenced_z_coordinates_mm": [-0.046, 0.0], "topology_vertex_envelope_mm": {}, "topology_vertex_points_mm": [[50.0, -50.0, 0.0]]}]
    with pytest.raises(ValueError, match="only 0 pad solids"):
        inspector._match_endpoint_centres_to_pad_product(products, records, routes, vias)
def test_product_inventory_reports_z_signature_counts():
    attach = _load()._attach_product_z_signatures
    products = [{"solid_entity_ids": [101, 102, 103]}]
    records = [
        {"entity_id": 101, "referenced_z_coordinates_mm": [1.53, 1.565]},
        {"entity_id": 102, "referenced_z_coordinates_mm": [1.53, 1.565]},
        {"entity_id": 103, "referenced_z_coordinates_mm": [0.2, 0.235]},
    ]
    attach(products, records)
    assert products[0]["referenced_z_signature_counts"] == [
        {"z_coordinates_mm": [0.2, 0.235], "solid_count": 1},
        {"z_coordinates_mm": [1.53, 1.565], "solid_count": 2},
    ]


def test_product_solid_coverage_reports_unmapped_brep_ids():
    coverage = _load()._product_solid_coverage
    products = [
        {"solid_entity_ids": [1, 2]},
        {"solid_entity_ids": [3]},
    ]
    mapped_count, unmapped = coverage(products, {1, 2, 3, 4})
    assert mapped_count == 3
    assert unmapped == [4]


def test_step_string_argument_parser_handles_escaped_quotes():
    parser = _load()._step_string_arguments
    assert parser("'crossbar_copper','designer''s copper','',(#1)") == [
        "crossbar_copper",
        "designer's copper",
        "",
    ]


def test_inspect_step_solids_rejects_step_without_solids(tmp_path):
    path = _write_step(tmp_path / "empty.step", include_solid=False)
    with pytest.raises(ValueError, match="no MANIFOLD_SOLID_BREP"):
        inspect_step_solids(path)


def test_inspect_step_solids_rejects_incomplete_step(tmp_path):
    path = tmp_path / "bad.step"
    path.write_text("ISO-10303-21;\nDATA;\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete ISO-10303-21"):
        inspect_step_solids(path)
