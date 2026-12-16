# SKY130 OTA/TIA validation plan

## Status

This document is a validation plan and evidence contract. It does not claim that the experimental OTA/TIA has passed real-PDK simulation. Existing synthetic-subcircuit ngspice tests validate deck syntax and helper control flow only.

## Required validation stages

1. **Deck provenance and PDK completeness**
   - Record the exact SKY130A PDK revision and model-library path. Generate a deterministic model-input fingerprint with `sky130_pdk_provenance(pdk_root)` from `n2s.backend.sky130_provenance`; the `sky130-ota-spice` and `sky130-tia-spice` CLI commands now save `sky130_pdk_provenance.json` beside the deck and include its path, file count and manifest hash in their report. They also record `deck_sha256`, computed from the exact OTA/TIA deck bytes written to disk. The manifest hashes the top-level ngspice library and all files under `libs.ref/sky130_fd_pr/spice` and explicitly documents that scope.
   - The OTA/TIA report explicitly sets `qualification.status` to `incomplete` and lists missing evidence. Generating a deck or successfully invoking ngspice cannot be mistaken for electrical qualification.
   - Confirm that the selected corner exists in the supplied model library and that every referenced subcircuit is resolved by ngspice.
   - Do not accept synthetic stubs as a foundry-model run.

2. **DC operating point**
   - Run operating point at TT first, then SS and FF where supported by the installed PDK.
   - Capture supply current, resistor bias current, reference diode voltage, tail current, both differential-pair drain currents, both internal drain voltages, output voltage and all MOS terminal voltages.
   - Fail the qualification check on missing/non-finite values, device terminal voltage outside the model's documented range, negative/zero bias current where a conducting branch is required, or output/common-mode outside configured limits.
   - Do not assume that a converged operating point is a valid amplifier operating point.

3. **Small-signal response**
   - Use a true differential excitation for OTA open-loop gain measurements and report the excitation definition.
   - Export complex response data, not magnitude-only values, so gain and phase can be reconstructed.
   - The OTA deck now uses equal and opposite 0.5 V AC input phasors (1 V differential) and exports real/imaginary output response; with that normalized stimulus the complex output is the open-loop voltage gain.
   - The TIA deck uses a 1 A AC current stimulus and exports real/imaginary output response; this yields complex transimpedance in ohms. These are measurement datasets, not yet interpreted qualification results.
   - Both decks request a single shared frequency scale in the `wrdata` output so the exported files have an unambiguous frequency/real/imaginary column layout.
   - Report low-frequency gain, unity-gain crossing and phase at crossing only when those values are measurable within the simulation sweep.
   - For the TIA, report transimpedance magnitude and phase versus frequency. The ideal Rf-Cf corner is a component-network estimate, not a measured closed-loop bandwidth.

4. **Loop stability**
   - Do not infer phase margin from the closed-loop transfer function.
   - Add a validated loop-break/injection fixture with DC bias preserved, and compare it against simple reference feedback circuits with known stable and unstable behavior before relying on the result.
   - Report loop gain, gain margin and phase margin with the injection location and method.

5. **Transient and overload**
   - Measure settling time, overshoot, slew rate, saturation, recovery and startup using several input amplitudes and representative source/load impedances.
   - Reject outputs clipped at either rail or responses that do not settle within the declared time window.

6. **Noise and PVT**
   - Add input-referred and output noise with resistor and device noise enabled.
   - Run supply, temperature and process corners; include mismatch/Monte Carlo only after deterministic corners are reproducible.

## Evidence schema

Each qualification run should save:
- `qualification.json`: status, PDK revision/hash, corner, tool version, model hashes, circuit parameters, numeric measurements, criteria and explicit limitations.
- `ngspice.log`: full simulator output and warnings.
- Raw AC/transient/noise datasets used to compute reported values.
- Generated deck and SHA-256 digest.

A result may be marked `passed` only when every required criterion is present and within a documented limit. Use `incomplete` when a required measurement is absent. Use `failed` for simulator errors or out-of-limit results. No threshold should be invented merely to make an experimental topology pass.

## Current known blockers

- The requirements in `docs/analog-electrical-requirements.md` are intentionally TBD.
- The six-MOS OTA and first-pass TIA have not yet been demonstrated against the real installed SKY130 model tree in the project CI.
- The TIA's feedback network and topology are experimental; loop stability is not established.
- The current synthetic ngspice tests do not validate PDK device behavior, bias suitability, gain, bandwidth, noise or process corners.
- The TIA's default 100 kOhm / 100 fF feedback values are exploratory, not selected product requirements.

## Next execution

Use the exact PDK root on the engineering machine. Each CLI command automatically saves the provenance manifest with its output artifacts:
```sh
n2s sky130-ota-spice --pdk-root <PDK_ROOT> --corner tt --simulate --output output/sky130-ota-tt
n2s sky130-tia-spice --pdk-root <PDK_ROOT> --corner tt --simulate --output output/sky130-tia-tt
```

Review operating points before running any corner sweep or drawing performance conclusions. Preserve raw logs and decks with the results.
