# Analog hardware requirements and qualification record

## Purpose and status

This document is the decision record required before selecting an amplifier, driver, ADC, power tree, connector, or fabrication stackup for the geometry-encoded copper matrix.

**Status: requirements not yet frozen.** Blank fields are intentional. The current 4 x 4 copper experiment and its SPICE defaults are exploratory fixtures, not product requirements. Do not convert those defaults into component-selection criteria or fabrication instructions.

A design may move to component selection only when every requirement marked **required** has an owner, a numeric target or an explicitly justified not-applicable entry, and a verification method.

## 1. System boundary

Record the intended system before choosing components.

| Item | Decision |
|---|---|
| Supported network topology (layers, fan-in/fan-out, activation placement) | TBD |
| Matrix dimensions for first physical prototype | TBD |
| Fixed-weight programming/update model | TBD |
| Input source type and upstream device | TBD |
| Output consumer / ADC interface | TBD |
| Intended operating environment | TBD |
| Prototype use case and success criterion | TBD |

## 2. Electrical requirements

Fill in target, minimum/maximum, units, rationale, and verification method for each row.

| Requirement | Required value | Rationale / source | Verification |
|---|---|---|---|
| Input voltage range per channel | TBD | TBD | Bench sweep / source model |
| Input current range per channel | TBD | TBD | Current measurement |
| Input common-mode range | TBD | TBD | DC sweep |
| Input source impedance and capacitance | TBD | TBD | Source specification / measurement |
| Matrix output range, differential | TBD | TBD | DC sweep |
| Output common-mode range | TBD | TBD | DC measurement |
| Small-signal bandwidth | TBD | TBD | AC sweep |
| End-to-end latency / settling time | TBD | TBD | Transient measurement |
| Output load resistance and capacitance | TBD | TBD | Interface specification |
| ADC input range and resolution | TBD | TBD | ADC specification |
| Total input-referred / output noise budget | TBD | TBD | Noise analysis / measurement |
| Allowed gain error and nonlinearity | TBD | TBD | Reference-vector comparison |
| Allowed crosstalk between outputs | TBD | TBD | One-channel-at-a-time test |

## 3. Power, thermal, and protection

| Requirement | Required value | Rationale / source | Verification |
|---|---|---|---|
| Available positive / negative rails | TBD | TBD | Supply specification |
| Maximum total power | TBD | TBD | Power budget / measurement |
| Maximum per-trace and per-via current | TBD | TBD | Current-density and thermal analysis |
| Maximum component / board temperature | TBD | TBD | Datasheet limits / thermal test |
| Startup, shutdown, and fault behavior | TBD | TBD | Sequencing and fault tests |
| ESD / surge environment | TBD | TBD | Product environment |
| Required input/output protection | TBD | TBD | Protection coordination review |

## 4. Physical and manufacturing requirements

| Requirement | Required value | Rationale / source | Verification |
|---|---|---|---|
| Board house and approved process | TBD | TBD | Written fabricator confirmation |
| Layer count and finished stackup | TBD | TBD | Fabricator stackup drawing |
| Finished copper thickness per layer | TBD | TBD | Fabricator specification |
| Trace width / spacing limits | TBD | TBD | Fabricator DFM rules |
| Finished hole / via and plating limits | TBD | TBD | Fabricator DFM rules |
| Copper resistance tolerance | TBD | TBD | Coupon measurement |
| Board outline, connectors, mounting | TBD | TBD | Mechanical review |
| Environmental / reliability class | TBD | TBD | Product requirement |

The existing KiCad stackup and geometry values are provisional assumptions only. They must be replaced by the selected fabricator's actual stackup and process limits before final routing and Gerber release.

## 5. Component qualification record

Create one row per candidate and attach the exact manufacturer datasheet and SPICE model revision.

| Function | Candidate / exact part number | Datasheet revision / URL | SPICE model revision / hash | Pinout verified | Requirements met |
|---|---|---|---|---|---|
| Input driver | TBD | TBD | TBD | No | No |
| TIA / amplifier | TBD | TBD | TBD | No | No |
| ADC | TBD | TBD | TBD | No | No |
| Power regulation | TBD | TBD | TBD | No | No |
| Protection | TBD | TBD | TBD | No | No |

Do not mark a component qualified from a generic behavioral model. Verify the vendor model's pin order, supply limits, input/output ranges, and model provenance against the exact datasheet.

## 6. Required simulation and bench evidence

The following evidence is required before prototype fabrication approval:

1. **DC operating point:** all channels and outputs within input common-mode, output swing, current, and power limits.
2. **Closed-loop AC response:** end-to-end gain, bandwidth, peaking, and channel-to-channel variation under the actual source, distributed copper, feedback network, and load.
3. **Loop stability:** a separately validated loop-gain injection method for the actual amplifier topology. Confirm the method against known stable and unstable reference circuits before interpreting phase/gain margins. Closed-loop transfer curves are not a substitute.
4. **Transient response:** settling, overshoot, slew limitation, saturation, recovery, startup, and overload behavior.
5. **Noise:** input-referred and output noise integrated over the required bandwidth, including resistor, amplifier, driver, and ADC contributions.
6. **Corners and tolerances:** supply, temperature, component tolerance, copper thickness/resistivity, via plating, and load corners.
7. **Thermal/current density:** trace, via, amplifier, driver, and regulator dissipation with an explicit safety margin.
8. **Manufacturing review:** stackup confirmation, DFM, annular rings, solder mask, copper pours, clearances, and drill tolerances.
9. **Prototype correlation:** measure copper resistance, transfer response, noise, bandwidth, and temperature, then compare with the model.

Each result must record tool/version, input files and hashes, parameter values, pass/fail limits, and generated artifact paths.

## 7. Loop-gain reference-method provenance

The current software implementation uses the Tian measurement convention documented by Analog Devices' dual-injection example:

- Voltage-injection run: measure `I(Vi1)` and `V(X1)`.
- Current-injection run: measure `I(Vi2)` and `V(X2)`.
- Map `A = -I(Vi2)`, `B = -I(Vi1)`, `C = V(X2)`, and `D = V(X1)` before applying the Tian equation.

A separate public ngspice/Xschem example from Johannes Kepler University demonstrates Tian analysis on a MOSFET-diode feedback loop. Its current probes are oriented differently and its reported expressions therefore use a different current-sign convention. Do not copy its raw current signs into the N2S implementation without translating probe orientation and verifying them against simulator output.

References:
- Analog Devices, *Dual-Injection Done Right: Tian's Loop Gain Method in LTspice, Part 6*: https://ez.analog.com/ez-blogs/b/engineerzone-spotlight/posts/dual-injection-done-right-tian-s-loop-gain-method-in-ltspice-part-6-of-7
- JKU, *Analog Circuit Design*, MOSFET-diode loop-gain example and Xschem testbench: https://github.com/iic-jku/analog-circuit-design/blob/main/xschem/mosfet_diode_loopgain.sch

CI now exercises two levels of loop-gain reference validation:

- The paired-runner unit tests use controlled/mock phasors to check orchestration and Tian algebra.
- The real-ngspice integration test in `tests/test_pcb_copper.py` runs both generated injection decks for a behavioral two-pole unity-feedback reference. It verifies complex AC export, source-current orientation, and recovery of the analytical two-pole return ratio for a stable positive-gain case and a deliberately unstable negative-gain case.

The latter is a genuine simulator-backed Tian reference-fixture test, but it is still a behavioral reference circuit, not a physical amplifier or vendor macromodel. Its success does not establish that arbitrary caller-authored decks preserve operating point, isolate one feedback loop, or have correct injection orientation. The next reference-harness milestone for hardware qualification must therefore:

1. Reproduce a documented transistor-level or vendor-model single-loop reference topology in two independently biased copies or equivalent independent runs.
2. Keep the DC operating point and loading at the injection break unchanged between voltage and current injection.
3. Record source/probe orientation and verify the signs from simulator AC results.
4. Recover an independently known return ratio over the sweep for stable and unstable reference cases.
5. Cross-check against an independent loop-gain calculation or characteristic equation before applying the method to the distributed-copper TIA.

The paired-runner output remains experimental analysis data for the actual TIA until its injection topology, loop isolation, operating-point preservation, multi-loop coupling and stability interpretation are separately validated.

## 8. Release gates

- [ ] Requirements in sections 1–4 completed and approved.
- [ ] Exact candidate components selected from documented requirements.
- [ ] Vendor model provenance and pinouts verified.
- [ ] DC, AC, transient, noise, corner, and thermal evidence reviewed.
- [ ] Loop-gain method validated against reference circuits and applied to the selected topology.
- [ ] Distributed copper model includes realistic sources, drivers, amplifier interfaces, and loads.
- [ ] Fabricator confirms stackup and design rules in writing.
- [ ] DFM review completed and fabrication outputs regenerated.
- [ ] Physical prototype measurements correlate with the model.
- [ ] Prototype release explicitly approved.

Until these gates are complete, generated Gerbers and drill files remain experimental CAD outputs and must not be treated as a qualified fabrication package.
