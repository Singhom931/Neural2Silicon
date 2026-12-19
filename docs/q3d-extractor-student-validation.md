# Q3D Extractor Student validation plan

## Purpose and scope

This is the physical-field-solver path for the fixed-weight copper PCB prototype when Ansys Electronics Desktop Student is available. Use **Q3D Extractor** for quasi-static conductor resistance and parasitic R/L/C/G extraction. This is a separate workflow from the existing Ansys SIwave handoff.

The Student product list used for this project includes Q3D Extractor but does not list SIwave. Do not describe a Q3D result as an SIwave result. Q3D is a useful first physical cross-check for the copper geometry; it is not a substitute for a complete PCB SI/PI workflow or board-house signoff.

No solver result is implied by this document. The current CI only generates the geometry/reference package and runs lumped ngspice simulations.

## 1. Generate the reference package

From the repository root, install the project and generate the normal prototype:

```cmd
python -m pip install -e .
python examples/pcb_copper_prototype/run_demo.py
```

Then prepare the external-solver reference package:

```cmd
python scripts/ci/prepare_siwave_validation.py --generated output/pcb-copper-demo/generated
```

The package is currently named `siwave_validation` because it is shared with the SIwave comparison adapters. It contains the geometry-only KiCad board reference, resistor-route and terminal CSV files, expected resistance values, a manifest and SHA-256 provenance. Its status is `prepared_not_solved`; it is not an Ansys result.

Keep the complete `generated` directory unchanged while preparing the physical model. If the source geometry or model changes, regenerate the package and do not compare an old solver export against the new reference.

## 2. Build/import a 3D copper model

Q3D needs actual 3D conductor geometry. A 2D route drawing or a logical KiCad netlist is not enough to establish finite copper resistance.

1. Start an Electronics Desktop project and create a Q3D Extractor design.
2. Import a STEP model if the CAD export contains the copper traces, pads, plated barrels and the four distinct copper layers as separate physical solids.
3. Inspect the imported model before assigning materials. Confirm that traces have finite width and thickness, that the four layers are at distinct Z elevations, and that the via barrels physically connect only the intended layers.
4. If the STEP export omits copper, do not proceed with a board-outline-only STEP file. Reconstruct the copper solids from the generated route/topology data in a CAD tool that can export STEP, or use another supported geometry-generation path.
5. Do not use the logical-net/net-tie board as proof of finite resistance. KiCad net ties are connectivity constructs; the electrical resistance model is represented separately.

The current provisional geometry assumptions are four copper layers, 35 µm copper thickness per layer, and a 1.6 mm FR-4 board with generic dielectric layers. These are placeholders. Replace them with the fabricator's confirmed stackup, copper weight/plating and dielectric data before treating extracted values as design evidence.

## 3. Assign materials and terminals

- Assign copper conductivity using the intended material and temperature. Record the exact conductivity and temperature in the solver project/report.
- Define the dielectric layers and their properties from the confirmed stackup if extracting capacitance or conductance. Do not silently rely on default substrate material.
- Preserve all 12 logical boundary-node groups from `terminal_coordinates.csv` and all 64 endpoint pads/vias. The 12 labels are four input nodes (`VIN_*`) and eight differential summing nodes (`SUM_P_*` / `SUM_N_*`).
- Create source/sink or terminal assignments at the physical pad surfaces that correspond to those named nodes. Keep the port ordering and reference convention identical to the generated manifest.
- Verify that the imported copper is not collapsed into one ideal logical net. The model must retain finite conductor geometry and the intended bus/via connectivity.

For the first check, extract DC resistance for one isolated copper trace between its named endpoint pads. Compare only like-for-like measurements: an isolated trace resistance must not be compared with an assembled-network equivalent resistance.

After the isolated-trace check, build the complete connected copper network and extract its multi-terminal resistance/admittance behaviour. Preserve the raw solver project, mesh settings, terminal definitions and unedited result exports.

## 4. Mesh convergence and result provenance

Run at least two successively refined meshes. Record the mesh settings and raw result at each refinement. Do not claim convergence from a single solve or from the solver's default status alone.

For each result, record:

- Electronics Desktop and Q3D version/build;
- imported STEP file name and SHA-256;
- copper and dielectric material properties, temperature and stackup source;
- terminal names, locations, grouping and reference node;
- mesh settings, element counts and solver messages;
- extracted resistance/admittance values for every refinement;
- the relative and absolute changes between successive refinements;
- any excluded geometry, simplification or solver warning.

The existing SIwave comparison scripts validate SIwave-specific export contracts. Do not feed Q3D exports into those adapters or label a Q3D extraction as SIwave. A Q3D-specific export adapter should be added only after the actual Q3D export schema and port definitions are available to test.

## 5. Acceptance sequence

1. **Import integrity:** verify all copper solids, layers, pads and via barrels visually and by object inventory.
2. **Single-trace check:** compare one isolated trace's Q3D DC resistance with the geometry-derived analytical/SPICE reference using the same length, width, thickness, conductivity and temperature.
3. **Layer/via check:** verify one representative inter-layer path and its via contribution.
4. **Network check:** compare the complete multi-terminal result only after the 12 boundary-node mapping and bus/via continuity are verified.
5. **Convergence:** retain at least two refined meshes and report both relative and absolute changes. Any acceptance thresholds must be explicitly approved; the proposed 2% value in the SIwave handoff is not an approved Q3D threshold.
6. **Correlation:** preserve solver project, raw exports and provenance alongside the generated reference package.

A successful Q3D solve would provide a physical-field-solver cross-check of the modeled copper geometry. It would not by itself qualify the TIA, establish loop stability, prove thermal/current-density safety, approve the stackup, or make the PCB fabrication-ready. Those still require a real amplifier and its model, circuit-specific stability/noise analysis, fabricator DFM and eventually physical measurements.

## Automated STEP geometry export

The CI pipeline now exports a STEP model from the geometry-only KiCad board using KiCad 9's `pcb export step` command with tracks/vias, pads, zones and inner-copper geometry included. The file is placed at `artifacts/pcb-copper/generated/q3d/crossbar_physical_copper.step`, with a neighbouring `.report.json` containing the source-board SHA-256, STEP SHA-256, file size, export options and basic STEP solid-entity counts.

This is an export-preparation milestone, not solver validation. A valid STEP exchange structure and solid-entity count do not prove that every conductor, via barrel, copper layer, terminal group or physical interconnect was correctly exported. Inspect the STEP in a CAD viewer and Q3D before assigning materials or solving. The exporter excludes component models and does not claim correct material assignments.

The export is generated from the single-net geometry carrier, not the logical-net/net-tie board. The logical net code is metadata and must not be interpreted as a zero-ohm physical short after import. Keep the accompanying terminal-coordinate and electrical-topology files with the STEP model.

## Latest verified STEP artifact inspection

Workflow run [50418341243](https://github.com/Singhom931/Neural2Silicon/actions/runs/50418341243) passed every workflow stage on commit `5793543e23f22231e9213aae4bac11d5f015959e`, including all 758 Python tests, both KiCad DRC checks, Gerber/drill export, the KiCad STEP export, hardware generation and artifact upload.

The downloaded artifact's STEP model is 16,201,135 bytes with SHA-256 `e3ddb3591ec19a470d3b99b8cedd710854e081c271b8ffbf4af42ca9e8da4a59`. The independent STEP inspection report recorded 365 `MANIFOLD_SOLID_BREP` solids, 365 closed shells, 10,595 advanced faces, 3,804 cylindrical surfaces and 6,791 planes. It also found 59,924 Cartesian points and the following referenced placement Z coordinates (mm): -0.046, -0.040, -0.035, 0.000, 0.200, 0.235, 1.295, 1.330, 1.530, 1.565 and 1.570.

These Z coordinates are model-placement evidence, not proof of the four copper layers: the STEP currently combines board/substrate and copper-related geometry, and the report has no authoritative per-solid layer/object labels. The extrema and dense clusters must not be used to infer copper-layer count until solid roles and Z-level ownership have been mapped from the KiCad export or validated in CAD. Likewise, solid/surface counts do not prove conductor continuity, terminal-pad mapping or finite copper thickness. No Ansys Q3D solver run was performed.
The STEP assembly also preserves four named product records. Following the STEP product-definition and shape-representation references in the downloaded CI artifact gives this direct-solid inventory:

| STEP product name | Direct BREP solids |
|---|---:|
| `crossbar_copper` | 44 |
| `crossbar_pad` | 320 |
| `crossbar_PCB` | 1 |
| `crossbar_physical_copper 1` (assembly) | 0 direct solids |

The product solid counts sum to 365 and cover all 365 BREP entities in this export. The inspector now records the product name, representation reference, direct BREP IDs, a referenced-Z signature histogram for each product, and any BREP IDs not reachable through a named product representation.

### Correlation against generated route and pad manifests

The same CI artifact contains `resistor_routes.json`, `bus_routes.json` and `kicad_board_report.json`. Their corresponding reference counts are 32 weight routes, 76 bus track segments, 64 endpoint vias and 64 plated-through-hole endpoint footprints. The 32 resistor routes are all assigned to `F.Cu`; the bus segments occupy `B.Cu`, `In1.Cu` and `In2.Cu`.

The 44 direct solids under `crossbar_copper` have these referenced surface-placement Z signatures:

| Referenced Z coordinates (mm) | Solids | Correlation |
|---|---:|---|
| 1.530–1.565 | 32 | Matches the 32 F.Cu resistor-route count |
| -0.035–0.000 | 4 | B.Cu bus-layer geometry band |
| 0.200–0.235 | 4 | In2.Cu bus-layer geometry band |
| 1.295–1.330 | 4 | In1.Cu bus-layer geometry band |

This is a strong count-and-elevation correlation between source manifests and STEP copper product solids. It is not yet a one-to-one route-ID association: STEP product records group the solid IDs but do not carry the generated route IDs. The inspector also records a reachable Cartesian-point envelope for each solid, but an initial matching experiment showed those coordinates are product-local and cannot be compared directly to the board-coordinate route manifest. The envelope includes surface-placement origins and is not a tessellated solid bounding box. STEP assembly transformations and KiCad's board-axis convention must be normalized before route-ID matching; no per-route correspondence is claimed.

The `crossbar_pad` product contains 320 direct solids arranged in five referenced-Z signature groups of 64 solids each. That count is consistent with 64 endpoint structures represented by multiple layer/barrel solids, but it does not establish that each group is a specific pad annulus or via barrel. A CAD import inspection must still verify the physical pad stack and plating continuity.

The `crossbar_PCB` product contains one substrate solid. The separate assembly product has no direct BREP item, as expected for a container of component representations. These product names and Z bands identify geometric groupings, not material assignments or electrical connectivity. No Ansys Q3D solver run was performed.

The inspection report now additionally records the unique Z coordinates of every parsed Cartesian point in the complete STEP model, separately from the subset reached by the solid/surface reference walk. This makes the full geometric envelope visible without promoting it to an electrical or layer inventory.

The current-head CI artifact from run [50421981739](https://github.com/Singhom931/Neural2Silicon/actions/runs/50421981739), commit `0223c40cea2b375190e268de38ad62a249bd1306`, was additionally inspected using only topological `VERTEX_POINT` references reached through each solid's BREP edge graph. In the KiCad STEP product-local frame, the observed plan transform is `x_step = x_board` and `y_step = -y_board`. Comparing each `F.Cu` route's centerline bounds expanded by half its declared trace width against the 32 `crossbar_copper` solids in the `1.530–1.565 mm` referenced-Z group produced 32 distinct route-to-solid matches. The maximum sum of the four absolute X/Y bound errors was approximately `0.007685 mm`; the minimum margin to each route's next-best solid candidate exceeded `24.8 mm`. This geometric envelope match is stronger than the earlier 32-count/Z-band correlation and can be automated with a conservative 0.02 mm aggregate bound-error limit and 1.0 mm ambiguity margin. It still does not prove the complete internal trace path, pad/via connectivity, conductor continuity, electrical resistance or Q3D validity; those remain CAD/solver checks. The workflow inspector now consumes `resistor_routes.json`, records each route ID and STEP solid entity ID, and fails closed on missing, duplicate, ambiguous or out-of-tolerance correspondence.

The endpoint-pad inspection was refined after a failed vertex-centre experiment on CI run [50425316791](https://github.com/Singhom931/Neural2Silicon/actions/runs/50425316791). In this KiCad STEP export, topological BREP vertices of the pad-stack sub-solids do not coincide with the nominal drill centre, so a nearest-vertex-to-hole-centre assertion is not valid and has been removed. The revised automated check verifies 64 unique `pad_id`/via records, exact agreement (within (10^{-7}) mm) between every bus-via centre and its corresponding resistor-route terminal, valid pad/drill diameter relationships, and one named `crossbar_pad` product containing 320 BREP solids that all exist in the complete STEP inventory. This is manifest/STEP-product inventory consistency, **not** per-solid pad-centre matching or proof of plated-barrel continuity. CAD import inspection is still required to identify annuli/barrel roles and verify the physical stack.

## CI STEP inventory inspection

Successful workflow run `50416193945` exported a 16,201,135-byte STEP model containing 365 `MANIFOLD_SOLID_BREP` entities, 365 closed shells, 10,595 advanced faces and 3,804 cylindrical surfaces. Its SHA-256 is `96203eca0926384c2e4393669427dba5aee2392d11a80d30f4c729ebe429d0ea`. The exporter report explicitly says the solver has not been run.

The workflow now performs a second, separate STEP entity-reference inspection. It inventories solid entities and the surface types referenced from their shells, and writes `crossbar_physical_copper.inspection.json` into the Q3D artifact directory. This is a structural check only; it is not a verified per-layer copper inventory, connectivity test or Q3D solution. The next CAD-side check remains importing the STEP model and confirming the physical copper solids and via connections are correct.
