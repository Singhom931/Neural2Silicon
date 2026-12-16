# Analog front-end electrical requirements — 4 × 4 copper prototype

## Status

This document records a **derived operating envelope**, not a completed amplifier design or component selection. Values below are calculated from the geometry report and electrical topology exported by CI #353. They assume bulk copper at 20 °C, the current 4 × 4 test matrix, ideal virtual-ground summing nodes, and independently bounded normalized inputs.

No op-amp, input driver, DAC, ADC, supply rail or protection component is selected by this analysis.

## Current prototype parameters

| Parameter | Current prototype |
|---|---:|
| Matrix | 4 inputs × 4 outputs |
| Physical copper elements | 32 (positive and negative branch per weight) |
| Copper thickness | 35 µm |
| Trace width range | 0.20–0.50 mm |
| Copper resistance range | approximately 0.150–1.500 Ω |
| Conductance range | approximately 0.667–6.667 S |
| Conductance scale | 6 S per unit weight |
| Input encoding | 1 mV per normalized input unit |
| Normalized input design assumption | each input independently in [-1, +1] |
| Existing generic TIA feedback resistance | 10 Ω |
| Existing generic output load | 10 kΩ |

The 10 Ω feedback resistance and 1 mV input scale are exploratory model settings, not chosen hardware requirements.

## Derived DC current envelope

For each input column j, the source current is:

`I_{src,j}=V_{in,j}\sum_i(G_{P,ij}+G_{N,ij})`

For each output row i, the two summing amplifier branch currents are bounded by:

`|I_{P,i}|\le V_{scale}\sum_jG_{P,ij},\quad |I_{N,i}|\le V_{scale}\sum_jG_{N,ij}`

Using the current exported 4 × 4 conductance matrix and `V_scale = 1 mV`, with each input independently constrained to [-1, +1]:

| Quantity | Worst-case bound |
|---|---:|
| Any one input driver's source current | 17.34 mA |
| Any one positive/negative TIA summing branch current | 10.17 mA |
| Current in an individual copper resistor trace | 6.67 mA |
| Differential row current before transimpedance conversion | 12.00 mA |
| Positive/negative branch output at 10 Ω feedback | about 101.7 mV |
| Differential output at 10 Ω feedback | about 120 mV |

These are analytical bounds for the current idealized topology. The source-current and TIA-branch figures are not measured board currents. Real bus/contact/via resistance, finite amplifier input impedance, input-driver output impedance, offsets and parasitic coupling can change them.

## Implications for component selection

1. **Input drivers:** must tolerate up to approximately 17.4 mA per column in this prototype envelope while maintaining the intended input voltage. Their output impedance must be included in the matrix model; the current generic simulation uses 10 mΩ and is not a realistic driver qualification.
2. **TIA amplifiers:** each positive and negative summing branch may need to sink/source approximately 10.2 mA through its feedback path. Check output current at the actual output swing and supply rails, not only the headline output-voltage range.
3. **Feedback network:** 10 Ω is a placeholder. Changing it changes output swing and feedback loading, but does not reduce current flowing through the copper matrix at a fixed input voltage.
4. **Bandwidth and latency:** no numeric system bandwidth target has been specified. A device cannot be responsibly selected from GBW alone; the complete TIA noise gain, feedback capacitance, input capacitance, layout parasitics and phase margin must be evaluated.
5. **Noise and resolution:** no ADC full-scale, required ENOB, signal bandwidth or allowable input-referred noise has been specified. These are needed to choose feedback resistance and amplifier noise performance.
6. **Supplies and common-mode:** the vendor-model harness defaults to ±5 V only as a testbench convenience. It is not a supply decision. The real input common-mode, output swing, input/output range and protection scheme remain undefined.
7. **Thermal and reliability:** current density, copper temperature rise, connector/contact limits, and board-house fabrication tolerances have not been qualified.

## Important scaling trade-off

The present copper conductance range is very high, so even a 1 mV input scale creates milliampere-level currents. Lowering input voltage reduces matrix current and output voltage proportionally. Raising TIA feedback resistance can restore output voltage, but increases the influence of feedback-network parasitics and may change noise and stability. Alternatively, scaling all programmed conductances downward reduces current at a given input voltage, but requires a larger transimpedance to preserve output scale.

The next design iteration should compare these choices quantitatively rather than select an op-amp around the current placeholder values.

## Information still required before choosing a real amplifier

- Required continuous and peak input range, including whether all four inputs may simultaneously reach full scale.
- Target analog bandwidth and maximum acceptable end-to-end latency.
- Output voltage range, output load and ADC input characteristics.
- Required resolution, SNR/noise floor and offset-error budget.
- Available positive/negative supply rails and power budget.
- Whether the input driver is external, DAC-based or on the same PCB.
- Whether one TIA per positive/negative row is the intended architecture, or whether a different differential readout is acceptable.

Until these are specified, the next safe engineering step is parametric circuit analysis across input scale, conductance scale, feedback resistance and amplifier macromodels—not choosing a part by name.


## Parametric scaling study and provisional operating point

The backend now exposes `sweep_analog_operating_points()` in `n2s.backend.pcb_copper`. It evaluates independent normalized input bounds against combinations of input voltage scale and TIA feedback resistance. The report includes worst-case input-driver, TIA-branch and trace currents, differential output-current/voltage bounds, total copper dissipation, feedback-resistor Johnson noise density and the passive `Rf × Cf` corner.

For a speed-oriented next iteration, a useful *candidate to simulate* is to reduce the input scale by 10× and raise feedback resistance by 10×:

| Metric | Existing exploration: 1 mV / 10 Ω | Candidate: 0.1 mV / 100 Ω |
|---|---:|---:|
| Maximum input-driver current | 17.33 mA | 1.733 mA |
| Maximum TIA branch current | 10.17 mA | 1.017 mA |
| Maximum individual trace current | 6.665 mA | 0.667 mA |
| Maximum differential row current | 12.00 mA | 1.200 mA |
| Differential output bound | 120 mV | 120 mV |
| Total copper dissipation bound | 64.08 µW | 0.641 µW |
| Feedback resistor Johnson noise density at 300 K | 0.407 nV/√Hz | 1.287 nV/√Hz |
| Passive `Rf × 1 pF` corner | 15.9 GHz | 1.59 GHz |

The candidate preserves the same ideal differential output bound while reducing matrix and TIA currents by 10× and copper dissipation by 100×. The trade-off is approximately 3.16× higher feedback-resistor voltage-noise density and a 10× lower passive Rf-Cf corner. These are first-order calculations, not simulated amplifier performance.

The Rf-Cf corner is **not** the closed-loop TIA bandwidth. Actual bandwidth, settling time, overshoot and phase margin depend on the selected amplifier's open-loop response, noise gain, input and PCB capacitance, feedback network, output load and layout. A high-speed design must verify those effects with the real vendor macromodel and extracted parasitics. The 0.1 mV / 100 Ω point is therefore a comparison candidate, not a frozen requirement or component choice.

Example:

```python
from n2s.backend.pcb_copper import (
    encode_fixed_weight_matrix,
    sweep_analog_operating_points,
)

design = encode_fixed_weight_matrix(weights)
report = sweep_analog_operating_points(
    design,
    input_peak=1.0,
    input_voltage_scales_v=(1e-3, 1e-4),
    feedback_resistances_ohm=(10.0, 100.0),
    feedback_capacitance_f=1e-12,
)
```

## Simulation diagnostics added after the initial requirements study

The prototype CI now performs an end-to-end small-signal AC characterization of the generic finite-gain TIA model when `ac_input_voltage_scale_v` is supplied to `generate_nonideal_frontend_spice_deck()`.

- The AC source magnitude is applied to each input source while retaining its DC operating-point value.
- The generated deck runs an ngspice logarithmic sweep from 1 Hz to 100 MHz at 100 points per decade.
- One `tia_ac_response_<row>.csv` file is written for each differential output, with frequency, magnitude and dB response vectors.
- AC characterization is optional; omitting the AC input scale leaves the DC-only deck behavior unchanged.
- The report explicitly scopes this as the end-to-end response for the supplied input vector. It is **not** an opened-loop/return-ratio measurement and cannot establish loop gain, phase margin or closed-loop stability.

The automated CI run for commit `efb963e` passed 381 Python tests, the 22-case copper/stackup/bus/front-end sensitivity sweep, both KiCad DRC checks (zero violations and zero unconnected items), Gerber and Excellon export, and the Yosys demo synthesis stage.

### Bus resistance and output sensitivity reporting

The sensitivity report now includes per-net resistance breakdowns for all 12 logical bus nets (`VIN_0..3`, `SUM_P_0..3`, and `SUM_N_0..3`). Each net reports trace, via and combined resistance. The report also records the output node with the largest absolute voltage change for each sensitivity case, alongside the per-output deltas.

The bus-resistance scale cases (0.1×, 0.5×, 1× baseline, 2× and 5×) are diagnostic perturbations of the extracted lumped resistance network. Their output changes are measured against the baseline case, not against an ideal circuit. A single maximum-over-outputs metric can hide differing per-output behavior; use the per-output deltas when interpreting trends.

These CI results establish repeatable software-level generation and simulation, not physical board performance. The prototype still lacks vendor-specific amplifier validation, field-solver extraction, measured parasitics, noise and stability qualification, thermal/current-density validation, fabrication-house stackup confirmation, and physical measurements. Gerber export and a clean KiCad DRC are not fabrication signoff.


## Feedback-resistor noise estimate available in the software harness

The backend helper `estimate_feedback_resistor_thermal_noise()` reports the
ideal Johnson-noise voltage density across the feedback resistor, its equivalent
input-current density, and white-noise RMS estimates over a caller-supplied
bandwidth and temperature. This is a first-order resistor-only calculation.
It excludes amplifier voltage/current noise, source and driver noise, PCB
leakage/coupling, ADC noise, frequency-dependent noise gain, and any filtering.
It must not be interpreted as a complete input-referred or output-noise budget.

## Loop-gain margin post-processing (not an injection implementation)

The backend helper summarize_loop_gain_response() now post-processes complex,
frequency-domain open-loop return-ratio samples. It reports every detected
0 dB gain crossover and -180 degree phase crossover, interpolates in
log-frequency, unwraps phase, and returns the worst observed phase and gain
margins. Tests include a known single-pole stable return ratio and a
three-pole case with negative phase margin, plus malformed input rejection.

This helper is deliberately separate from the existing closed-loop TIA AC
summary. It does not create an injection deck, implement Middlebrook/Tian
injection, or establish that a supplied return-ratio dataset was measured
correctly. A valid result still requires a topology-appropriate injection
method that preserves DC bias and loading, followed by validation against
known stable and unstable circuits. Crossovers outside the measured frequency
range cannot be inferred, and multiple crossings require full Nyquist/context
interpretation. No phase-margin claim should be made from the synthetic
closed-loop AC tests or this post-processor alone.



## Caller-defined vendor TIA parameter-corner deck generation

The helper generate_vendor_tia_corner_decks() creates a separate integrated
distributed-copper/vendor-amplifier SPICE deck for each explicitly named
parameter corner. Common settings can be supplied once, with per-corner
overrides for input scale, driver resistance, supply rails, feedback resistance
and capacitance, and output loads. Unsupported fields and duplicate/invalid
corner identifiers are rejected.

This is deck generation, not automated corner qualification. The caller must
choose physically justified values from component datasheets, vendor model
guidance and the intended operating environment, then execute and analyze each
deck. Temperature, process-model corners and PCB geometry are not swept
automatically. Closed-loop AC response does not establish loop stability.
