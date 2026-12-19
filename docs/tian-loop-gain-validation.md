# Tian dual-injection reference validation

## Purpose

This note records the scope and evidence for the portable ngspice Tian reference
fixture. It separates validation of the measurement pipeline from qualification
of the distributed-copper TIA.

## Reference circuit

`generate_tian_reference_decks()` creates two matched copies of a behavioral
two-pole amplifier in unity feedback:

\[
A(s)=\frac{A_0}{(1+s/\omega_1)(1+s/\omega_2)}
\]

The voltage-injection deck drives the series voltage source with 1 V AC and
sets the parallel current source to 0 A AC. The current-injection deck sets
the voltage source to 0 V AC and drives the current source with 1 A AC.
Both sources have zero DC value in both decks, so the DC circuit and feedback
connection are unchanged between runs.

The source orientation is chosen to match the Tian measurement mapping used by
the N2S extraction function:

- A = -I(Vinj) from the current-injection run.
- B = -I(Vinj) from the voltage-injection run.
- C = V(nfb) from the current-injection run.
- D = V(nfb) from the voltage-injection run.

The sign of ngspice voltage-source current is orientation-dependent. The
mapping above is therefore part of the fixture contract, not a universal
assumption for arbitrary decks. If a source or ammeter is reversed, its
measurement mapping must be changed and independently checked.

## Analytical expected result

The fixture's intended return ratio is the behavioral amplifier open-loop
transfer A(s) above. The stable reference uses positive A0. Its negative
feedback characteristic equation is

\[
(1+s/\omega_1)(1+s/\omega_2)+A_0=0.
\]

For positive A0, the second-order polynomial has positive coefficients and
stable poles. The deliberately unstable reference uses negative A0 with
magnitude greater than one, making the constant term negative and producing
one right-half-plane pole. The reference is a behavioral software fixture, not an amplifier macromodel.
A positive gain is used for the stable negative-feedback case. A negative gain
with magnitude greater than one gives the deliberately unstable positive-
feedback case.

## What CI establishes

The current workflow contains an explicit real-ngspice integration test in
`tests/test_pcb_copper.py`. It generates both injection decks using
`generate_tian_reference_decks()`, executes them through
`run_tian_dual_injection_analysis()`, parses the complex voltage-source
current and feedback-node phasors, and compares the recovered complex return
ratio against the analytical two-pole transfer function at every frequency
sample. The test is parameterized for both positive and negative open-loop gain
and is skipped only when ngspice is unavailable.

This is the evidence boundary of that test:
- both ngspice injection decks execute for the controlled behavioral circuit;
- complex AC export and parsing are exercised through the real simulator;
- the source-current sign convention is checked for this exact source
  orientation;
- the Tian algebra and paired-run orchestration recover the declared
  analytical two-pole reference in stable and deliberately unstable cases.

It does **not** validate a physical amplifier, a vendor macromodel, the
injection topology of the distributed-copper TIA, or stability of that TIA.
It also does not establish that a user-authored testbench preserves its DC
operating point or isolates only one feedback loop. Those remain separate
circuit-specific review and verification gates.

## Why the TIA needs a multi-loop assessment

The integrated TIA has multiple positive/negative channels. Their summing nodes
are not necessarily independent: matrix resistors connect each summing node
to shared input-bus trunks, and those trunks are driven through finite input
source resistance. Consequently, perturbing one channel can alter the voltage
seen by another channel through the shared input network. Shared supply and
model parasitics may add further coupling when a real amplifier model is used.

A scalar single-loop return ratio is justified only after demonstrating that
the other feedback loops remain appropriately closed and that cross-coupling
is negligible or otherwise accounted for. The next step is to construct and
validate a multi-loop return-ratio representation (or prove a justified
decoupling approximation) for the actual channel topology. Do not apply the
single-loop reference result directly to each TIA channel and call that a
stability qualification.

## Remaining validation gates

1. Derive the multi-loop injection and measurement equations for the actual
   channel/interconnect topology, including source and load impedances.
2. Verify the matrix method on known stable and unstable coupled reference
   circuits before applying it to the TIA.
3. Check operating-point preservation and source/probe orientations for every
   injection configuration.
4. Use the selected vendor model and approved device pin/supply limits.
5. Correlate simulated results with a physical prototype before release.

The reference deck is a software validation fixture only; it is not a
recommended op-amp model or hardware design.


## Sequential multi-loop return-ratio algebra

The first extension toward the coupled TIA is the normalized determinant
function (NDF) composition helper,
`calculate_normalized_determinant_function()`. Given ordered sequential
return ratios, it computes

\[
\mathrm{NDF}(s)=\prod_{i=1}^{N}(1+RR_i(s)),\qquad
RR_{\mathrm{total}}(s)=\mathrm{NDF}(s)-1.
\]

The order is meaningful: each `RR_i` must be extracted after neutralizing
the previously handled active loop sources while retaining the remaining
loops and their terminations. The helper only performs the algebra and keeps
the supplied order in its report. It does not build these experiments, prove
the all-loops-nulled network is stable, or perform Nyquist encirclement
counting. In particular, individual loop margins are not a substitute for
the overall NDF/total-return-ratio assessment. This follows the sequential
multi-loop decomposition described in the circuit-based NDF literature
(see <https://doi.org/10.1049/cds2.12050>).



## Explicit-contour Nyquist winding helper

The next small utility, `count_nyquist_encirclements()`, counts the winding
number of a caller-supplied, explicitly closed complex contour around the
origin. Positive winding is counterclockwise; negative winding is clockwise.
It rejects open contours and sampled or linearly interpolated segments that
touch the origin. CI exercises clockwise, counterclockwise, multiple-turn,
zero-winding, and invalid-contour cases.

This is intentionally only a geometric primitive. The caller must construct
the complete Nyquist contour with correct orientation and endpoint closure.
The helper does not infer the negative-frequency branch, count open-loop
right-half-plane poles, or declare closed-loop stability. For NDF analysis,
it can support the contour-winding step only after the sequential loop
measurements and stable all-loops-nulled base have been independently
established.


## Sequential paired-run orchestration

`run_sequential_multi_loop_tian_analysis()` now accepts an ordered list of
loop experiments. Each entry supplies the two Tian decks and an explicit
`neutralized_loops` list. The helper checks that this list exactly matches
the previously measured loop names, runs each voltage/current pair in a
separate output directory, checks that every loop uses the same AC frequency
grid, and composes the extracted ratios with the NDF helper.

The order check prevents a common bookkeeping error, but the neutralization
metadata is caller-asserted: the function does not parse SPICE topology or
prove that a deck actually neutralizes the earlier active sources while
preserving the remaining loops. The report therefore marks topology and
all-loops-nulled base stability as `not_verified`. The actual decks still
require circuit-level review and a stable-base proof before interpreting an
NDF Nyquist result as a stability conclusion. CI's orchestration test uses
controlled return-ratio fixtures; it validates ordering, run separation and
NDF composition, not a coupled physical TIA.


## Coupled two-loop matrix reference

`decompose_two_loop_return_ratio_matrix()` adds an analytical cross-check
for a coupled two-loop return-ratio matrix (L(s)). Under the convention
that the return difference is (det(I+L)), eliminating loop (i) first
gives

[
RR_i=L_{ii},qquad
RR_j=L_{jj}-\frac{L_{ji}L_{ij}}{1+L_{ii}}.
]

The product of the two sequential factors must equal (det(I+L)).
A non-zero off-diagonal coupling fixture checks this identity for both
elimination orders; the individual sequential ratios change with order,
while the determinant/NDF is invariant. This is a matrix-algebra reference,
not an ngspice coupled-circuit extraction. It checks the Schur-complement
bookkeeping needed for a future coupled SPICE fixture, but does not validate
how a physical circuit's return-ratio matrix is obtained.


## General N-loop Schur-complement bookkeeping

The analytical helper `decompose_multi_loop_return_ratio_matrix()` generalizes
the two-loop Schur reduction to an arbitrary supplied N×N complex return-ratio
matrix. It applies the selected loop permutation, records each pivot, and
successively forms the Schur complement. The product of the resulting
sequential factors is checked against `det(I + L)` at every frequency sample.
The legacy `decompose_two_loop_return_ratio_matrix()` entry point remains as a
backward-compatible wrapper.

Regression coverage uses a coupled three-loop frequency-dependent matrix and
checks all six elimination orders, determinant invariance, malformed order
rejection, invalid pivot tolerance, and a singular pivot that appears only
after the first reduction. This is a generalization of matrix algebra only:
the supplied matrix is still assumed to be a return-ratio matrix. The routine
does not derive it from the copper network or ngspice, prove that loops were
physically neutralized, establish all-loops-nulled base stability, or qualify
the TIA.

## ngspice coupled two-port matrix reference

`generate_coupled_two_loop_reference_decks()` creates two independent
basis-excitation decks for an abstract 2x2 return map. Each deck applies a
unit AC signal to one injection port and zero AC signal to the other. Four
gain/RC branches implement the known frequency-dependent matrix entries, and
two behavioral summing sources produce the returned signals. The runner
executes both decks, parses both complex outputs, places them into the two
columns of L(jw), and compares every complex matrix sample against the
analytical gain/pole definition. It then runs the existing Schur/determinant
identity check on the ngspice-extracted matrix.

The reference intentionally includes non-zero off-diagonal terms in both
directions. It therefore exercises actual simulator-based cross-coupled
phasor extraction, not merely a diagonal or scalar loop. The report records
the two excitation runs, measured and expected complex matrices, maximum
absolute error, and determinant-identity residual.

This closes a narrow software-method gate: independent two-port excitation,
complex ngspice export/parsing, matrix assembly and Schur bookkeeping are
checked together on a controlled linear circuit. It does **not** establish
that the same injection sources can be placed into the distributed-copper
TIA without changing its operating point or topology. It is not a physical
op-amp model, does not prove an all-loops-nulled base stable, and does not
perform a Nyquist stability conclusion. The TIA still needs a circuit-specific
derivation of its loop breakpoints, source/probe orientations, sequential
neutralization and base-network stability.


## Eight-port basis-excitation validation boundary

## Machine-readable scope in multiport reports

The scalable basis-excitation helper now tags both its generated-deck metadata and
its completed ngspice report with `measurement_kind = controlled_transfer_matrix`.
It also records `loop_gain_extracted = false`,
`return_ratio_matrix_extracted = false`,
`all_loops_nulled_base_stability = not_verified`, and
`hardware_qualification = false`. These fields are intentional fail-closed metadata:
they prevent the successful basis-excitation simulation from being consumed as
feedback return-ratio or stability evidence by downstream tooling.

The scalable reference helper, `generate_coupled_multiport_reference_decks()`
and `run_coupled_multiport_reference_analysis()`, now exercises an eight-port
basis-excitation pipeline with ngspice. Each run excites one independent input
and exports all eight returned voltages. The report assembles the frequency-
dependent complex matrix and compares it with a known analytical first-order
reference. The integration test uses eight separate ngspice runs, checks the
full 8 x 8 matrix at every frequency sample, and includes non-zero off-diagonal
terms.

This is stronger evidence for the basis-excitation, complex AC export, parser,
frequency-grid matching and matrix assembly infrastructure than the earlier
two-port-only controlled fixture. It is still a **transfer-matrix** test:
the generated network uses controlled sources and RC branches with a known
analytical map. Its ports are not feedback-loop breakpoints, and its returned
voltages are not Tian return ratios or a measured `I + L(s)` characteristic
matrix. It therefore does not provide loop-gain, NDF, Nyquist, phase-margin or
stability evidence for the distributed-copper TIA.

The vendor-TIA topology audit provides the next grounded interface inventory:
for each positive/negative channel it identifies the op-amp output, inverting
summing node, feedback resistor, optional feedback capacitor and output load.
It also builds a reduced passive coupling graph from matrix, bus, via and input
driver resistors with independent input sources nulled. The graph reports
connectivity paths only; a path does not quantify coupling magnitude or prove
that a candidate loop-opening experiment preserves the required terminations.

Before adapting basis excitation to the TIA, the next test fixture must
represent feedback-loop injection ports and distinguish at least:
1. the physical feedback branch cut and its DC restoration path;
2. the injected voltage/current pair and measured return variables, including
   source-current sign/orientation;
3. the remaining closed-loop port terminations during each independent
   excitation;
4. the all-loops-nulled base circuit and its independently established
   stability; and
5. the recovered matrix characteristic determinant compared with a known
   coupled stable and unstable reference.

Until those quantities are explicit and the fixture recovers them against
analytical cases, the eight-port helper must remain classified as transfer-
matrix infrastructure rather than loop-stability analysis.

## Actual vendor-TIA feedback topology inventory

The new `audit_vendor_tia_feedback_topology()` helper audits the generated
vendor-TIA SPICE netlist before attempting any loop-break modification. It
checks the op-amp pin mapping, each output-to-summing-node feedback resistor,
the parallel feedback capacitor when enabled, and the output load for every
positive/negative channel. It reports the number of feedback branches and the
shared matrix/input-bus coupling context.

For the default 4 x 4 prototype this identifies eight local feedback branches
(four positive and four negative). These are the candidate local feedback
ports; they are **not** evidence that the eight loops are independent. The
matrix resistors and shared finite-impedance input bus couple the summing-node
network, so a multiport experiment must account for the full connected
network.

This helper is intentionally an audit, not an injection generator. Its report
marks `loop_breakpoint_status = not_instrumented`,
`return_ratio_matrix_extracted = false`, and
`all_loops_nulled_base_stability = not_verified`. It rejects malformed
feedback endpoints and pin maps rather than silently describing a different
circuit. The next implementation must establish the multiport source/probe
equations and validate them against coupled ngspice reference circuits before
altering the integrated TIA deck.



## Ordered eight-port feedback experiment manifest

The topology audit now emits
`multiport_experiment_manifest`, an ordered eight-port plan assembled from
the audited feedback resistor/capacitor endpoints. Each entry records its
port terminals and branch references, requires a DC-restoration path, and
states that every non-injected feedback loop must remain terminated. The
manifest also provides a sequential loop order, listing prior loops to
neutralize and later loops that must remain terminated at each step.

This is a planning artifact, not an instrumented circuit. Injection source
pairs, source polarity, probe mapping and return-ratio columns remain
explicitly unvalidated. It does not rewrite the vendor deck, claim matched
operating points, prove the all-loops-nulled base stable or make a Nyquist
stability conclusion. The next gate is to implement and validate the paired
source/probe equations against coupled stable and unstable ngspice references
before modifying the actual TIA topology.


## Fail-closed manifest readiness bookkeeping

`evaluate_vendor_tia_feedback_manifest_readiness()` evaluates the manifest's
required gate names against a caller-supplied evidence mapping. Every gate must
be present with the literal boolean value `True`; missing, false, null, or
non-boolean truthy values keep the result at `planning_only`. This prevents
an incomplete evidence dictionary from being mistaken for a validated
experiment plan. Extra evidence keys are reported but do not satisfy a
required gate.

The helper is deliberately not an evidence validator: it does not inspect a
SPICE deck, prove DC operating-point equality, verify source/probe polarity,
check terminations or establish all-loops-nulled stability. A caller must
produce each evidence flag from separately tested circuit-level checks. Even
when all flags are true, the result is only `ready_for_independent_review`,
not a stability conclusion or permission to call the vendor TIA qualified.

## DC operating-point consistency in the controlled reference

The DC-restored two-port reference runner additionally exports the DC
operating-point voltages at both injection source nodes and both return nodes.
It requires all four probes in both runs and rejects a paired-run mismatch
under the configured tolerances. The report records the reference values and
per-node deltas. This validates operating-point consistency for the controlled
reference only; it does not prove bias preservation for a vendor amplifier or
validate a physical loop break.

## DC restoration path evidence for paired feedback-port references

The controlled DC-restored reference runner now records both terminals of each
injection source during the operating-point analysis. It verifies that the
source-side DC voltage remains zero in both independent excitation runs,
records the restoration resistor current computed from its measured terminal
voltages and the declared resistance, and rejects a non-zero source bias or
unexpected restoration current. The report retains the per-run node values,
source-voltage errors and restoration currents.

The regression coverage includes a passing ngspice run, a deliberately
non-zero injection-source DC bias, a deliberately injected restoration-current
error, and missing operating-point probes. These checks strengthen the
DC-restoration contract for the controlled reference fixture only. They do
not establish that a real op-amp loop break preserves the operating point:
the generator remains an abstract two-port map, not the vendor TIA feedback
network. The next gate remains to insert reviewed source pairs at audited
feedback-branch terminals while preserving the actual Rf/Cf topology and all
other channel terminations, then verify the complete measured return-ratio
matrix against a coupled circuit with known stable and unstable behavior.



## Caller-supplied linear base-pole analysis

`analyze_linear_base_poles()` classifies the eigenvalues of an explicitly
supplied continuous-time state matrix. It separates asymptotically stable,
unstable, and marginal/unresolved cases using a configurable real-part
tolerance. The tests cover stable, unstable, near-imaginary-axis and malformed
models.

This is only a state-space mathematical primitive. It does not derive the
matrix from a generated SPICE deck, identify or null feedback loops, or prove
that a supplied matrix represents the all-loops-nulled circuit. Therefore it
cannot satisfy the all-loops-nulled stability gate in the vendor-TIA feedback
manifest. The next required work is a topology-derived state-space or
small-signal operating-point linearization for the controlled circuit fixture,
followed by independent comparison with ngspice poles. Only after that
derivation is validated should the same method be adapted to the vendor TIA.


### Deterministic pole report contract

The linear base-pole report now retains the supplied state matrix (in
per-second units), emits poles sorted by real part and then imaginary part,
and keeps conjugate/repeated poles explicit. Sorting is deterministic and
does not round poles or alter the stability decision. This improves evidence
traceability when comparing independently computed state-space and simulator
results; it still does not derive the state matrix from SPICE.


## Exact feedback-element inventory gate

The vendor topology audit now compares every feedback-prefixed resistor and
capacitor in the generated deck against the exact per-channel inventory implied
by the matrix shape and configured feedback capacitance. Missing expected
branches and unexpected extra `R_FB_*`/`C_FB_*` elements are rejected before
a manifest is produced. Regression tests cover extra resistor, extra
capacitor, and missing resistor cases.

This closes only an inventory-consistency gap in the existing audit. It does
not establish that the selected branch is a valid loop break, preserve the
op-amp operating point after injection, prove sequential neutralization, or
demonstrate all-loops-nulled stability.


## State-matrix pole classifier regression coverage

The test suite now exercises `analyze_linear_base_poles()` against explicit
stable real poles, a complex-conjugate stable pair, an unstable right-half-plane
pole, a pole on the imaginary axis, and a near-axis pole inside a configured
unresolved tolerance band. Invalid matrix shapes, non-finite entries and
invalid tolerances are rejected.

These are deterministic mathematical tests of the supplied continuous-time
state matrix. They do **not** derive a state matrix from a SPICE deck, model an
active vendor amplifier, identify the all-loops-nulled physical circuit, or
satisfy the vendor-TIA stability gate.


## Passive R/C SPICE topology extraction

`derive_passive_rc_state_matrices_from_spice()` converts a deliberately narrow
independent two-terminal resistor/capacitor netlist into grounded nodal
conductance and capacitance matrices. It accepts positive finite values with
standard scale suffixes, rejects duplicate references, unsupported devices,
directives and continuation syntax, and requires each state node to have a DC
resistive path to node 0. The resulting G/C model is passed through the existing
positive-definite passive state-model checks.

The regression suite checks the matrix entries against a two-node hand-derived
network, node-order permutation, suffix parsing, malformed and unsupported
elements, floating DC nodes, and a capacitance-floating state. A guarded
ngspice test regenerates the equivalent passive network and compares its
natural poles against the G/C eigenvalues. The report records both absolute
and relative pole error; the regression uses the configured relative tolerance
because ngspice's printed pole precision can produce a non-zero absolute
difference for large-magnitude poles even when the relative match is tight.

This extractor does not support controlled sources, dependent sources,
subcircuits, semiconductor devices, op-amp macromodels, or vendor TIA decks.
Its poles describe only the supplied passive R/C netlist; they do not establish
the stability of the all-loops-nulled distributed-copper TIA or any active
amplifier.


## DC operating-point comparison gate

`compare_vendor_tia_operating_points()` compares two caller-supplied maps of
parsed DC node voltages. It requires identical node inventories (case
insensitive), rejects duplicate/invalid node names and non-finite values,
and reports per-node absolute error, relative error when defined, and the
allowed error under the caller's absolute/relative tolerance policy.

The pass criterion for each node is:

`abs(candidate - reference) <= max(abs_tolerance_v, relative_tolerance * abs(reference))`

The report includes the maximum absolute error and names every node outside
tolerance. Its `simulation_performed` field remains false: this function only
compares input data. Tests cover passing and failing tolerance cases, near-zero
reference values, mismatched inventories, non-finite values, case-insensitive
duplicate names, and invalid tolerances.

This helper is not yet wired to run the original and series-injected decks,
and it compares node voltages only—not device branch currents, internal
macromodel states, or every possible operating-point quantity. Until paired
ngspice execution collects the same explicitly selected node and branch-current
inventory from both decks under identical conditions, a passing result is only
a numerical comparison of the supplied maps, not circuit-wide operating-point
equivalence.

## Series voltage-injection topology-preserving candidate

`generate_vendor_tia_series_voltage_injection_deck()` constructs a different
candidate from the cut-deck approach above. It retains every audited parallel
feedback R/C element and moves the branch terminal shared with the amplifier
output to a generated internal node. A zero-DC AC voltage source is inserted
between the original output terminal and that internal node. At DC, the ideal
zero-volt source reconnects the original feedback branch; at AC, it applies a
series perturbation across the inserted source.

Before rewriting, the helper re-runs the topology audit and rejects ambiguous
deck edits: duplicate device references, continuation syntax, unsupported
directives, feedback elements that are not exactly two-terminal R/C devices,
missing feedback branches, generated source-reference collisions, and
generated-node collisions. The emitted report records the source polarity and
the relocated branch inventory.

The accompanying regressions check that all selected parallel feedback
elements move together, all other audited feedback elements remain present,
the generated source is in series with the branch, and malformed inputs are
rejected. CI #946 passed this coverage as part of the full workflow.

This candidate is **not** a loop-gain measurement. In particular, the zero-volt
DC source establishes structural DC connectivity, but no simulation has yet
compared operating points against the original deck. Its source-current sign
and probe orientation have not been validated in a matched paired experiment.
It does not neutralize other coupled feedback loops, establish a stable
all-loops-nulled base, extract a return-ratio matrix, or support a phase-margin
or Nyquist conclusion. Do not substitute its raw voltage/current phasors for a
Tian return-ratio result.

The next validation step is to execute original and series-injected decks at
the same DC operating point, compare every relevant node voltage and branch
current under stated tolerances, then validate paired voltage/current injection
and sign conventions against independently known coupled stable and unstable
reference circuits. Only after those gates pass should this approach be
considered for the distributed-copper vendor-TIA topology.

## Topology-bound single-port voltage-injection candidate

`generate_vendor_tia_voltage_injection_cut_deck()` now takes the generated
vendor-TIA deck and its model/deck report, re-runs the feedback topology audit,
and selects one exact audited loop identifier. It removes every parallel
feedback element on that port (the feedback resistor and, when present, its
parallel capacitor), then inserts a zero-DC AC voltage source and a separate
DC-restoration resistor across the audited positive/negative terminals. All
other device lines, including the other feedback branches, are retained.

The generated control block exports the raw port voltage and voltage-source
current for the selected excitation. The report states the source-current sign
convention and keeps `return_ratio_measured = false`,
`operating_point_match_verified = false`,
`non_injected_loop_terminations_verified = false`, and
`all_loops_nulled_base_stability = not_verified`.

This is a first topology-bound candidate deck, not a complete Tian paired
injection experiment. In particular, it does not yet generate the paired
current-injection deck, derive the Tian return-ratio equation for this physical
port, verify operating-point equivalence against the unmodified circuit, or
prove that the unchanged non-injected loops are adequate terminations. It must
be exercised against controlled coupled stable/unstable references and checked
for bias preservation and source/probe orientation before it can contribute
return-ratio evidence for the vendor TIA.


## Nyquist argument-principle accounting

`analyze_nyquist_stability()` applies the argument principle to a caller-
supplied, explicitly closed determinant contour `det(I + L(s))`. The contour
must use the standard right-half-plane Nyquist orientation (imaginary axis
from negative to positive frequency, closed through the right-half-plane
semicircle). With the codebase's counterclockwise-positive image winding
convention, the RHP closed-loop zero count is `Z = P - winding`, where `P`
is the separately established open-loop RHP pole count, including
multiplicity.

The helper rejects invalid pole counts, contours that touch/pass through the
origin, non-closed contours, and winding/pole combinations inconsistent with
the declared orientation. It reports the argument-principle zero count, but
always returns `not_classified_unvalidated_evidence` and
`stability_conclusion_provided = false`. The completeness boolean is retained
only as caller-attested metadata; it cannot establish contour or pole-count
validity.

This is argument-principle bookkeeping, not automatic Nyquist construction.
The caller remains responsible for validated return-ratio/determinant data,
negative-frequency symmetry, low/high-frequency coverage, interpolation and
large-arc closure, and the open-loop RHP pole count. A stability conclusion
requires independently validated circuit-derived loop data, pole count and
complete contour. This helper does not validate a vendor TIA loop break,
the all-loops-nulled base, or any physical amplifier.

## Candidate-deck structural preservation audit

The voltage-injection candidate validator now compares more than device
inventories. It also captures the original deck's non-device structure:
SPICE directives, the `.control` / `.endc` delimiters, and simulator-control
commands. The candidate must preserve this structure exactly after removing
only the three measurement commands intentionally inserted by
`generate_vendor_tia_voltage_injection_cut_deck()`.

This catches accidental or malicious changes to model includes, simulator
options, temperature/directive settings, analysis commands, and existing
control commands that a device-only comparison would miss. Regression tests
mutate a simulator option and inject an extra control command; both must be
rejected. The ordinary device-inventory checks continue to ensure that only
the selected feedback branch is removed and the declared injection source
and DC-restoration resistor are added.

The check is still a textual structural audit of the supported generated
SPICE subset. It does not parse arbitrary SPICE semantics, compare simulated
operating points, prove termination adequacy, or establish loop gain or
stability. The candidate remains an experiment-deck construction aid only.


## Distributed-copper DC series-injection paired operating-point check

CI #1009 passed the integrated characterization workflow on commit
`84c7012b08e7fc59e1c07d81ef17a01f3c8465cb`. This validates the existing
standalone paired-operating-point unit fixture, but that CI version did not
yet include an end-to-end paired comparison of the generated distributed-copper
TIA deck and its topology-preserving series-injection candidate.

A follow-up integration was added to
`scripts/ci/characterize_vendor_distributed_network.py`. It now runs the
original and transformed decks in separate ngspice working directories,
compares selected output and feedback-port node voltages plus unchanged
top-level resistor currents, and retains the inserted source current as a
candidate-only observation. The AC/transient response files continue to come
from the untouched original-deck simulation. A JSON comparison report is
written alongside the other characterization artifacts.

This check establishes only numerical DC operating-point agreement for the
listed probes and the supplied synthetic behavioral amplifier. It does not
validate AC injection polarity, reconstruct a return-ratio matrix, establish
sequential loop neutralization or the all-loops-nulled base, or prove stability.
The next gate is to validate paired AC extraction on the known coupled
two-port reference before extending the method to the distributed-copper TIA.


## Independent per-port series-injection DC equivalence

The integrated characterization script now generates a separate zero-DC
series-voltage-injection candidate for every feedback port in the freshly
audited distributed-copper TIA. For each candidate, it runs the original and
transformed decks in isolated ngspice directories and compares the four
differential output nodes, the selected feedback-port terminals, and the
currents through every unchanged top-level resistor. The inserted series
source current is captured only as a candidate-side observation.

The resulting `series_injection_operating_point_comparison.json` report records
the audited loop order and each independent comparison. The experiment is
deliberately not sequential: no earlier loop is neutralized when another loop
is tested. The report keeps `sequential_neutralization_verified = false`,
`return_ratio_matrix_measured = false`, and
`stability_conclusion = not_provided`.

This closes a useful DC-preservation gate for each of the eight structurally
generated series-injection candidates under the supplied synthetic behavioral
amplifier. It does not validate AC source/probe polarity, extract a Tian return
ratio, establish remaining-loop termination adequacy, or qualify any real
vendor op amp or fabricated PCB. The next gate remains paired AC method
validation on a known reference, followed by a topology-verified sequential
multi-loop experiment.


## Distributed TIA series-injection current KCL check

The integrated synthetic distributed-copper characterization now exports a
third complex AC vector for each independently injected feedback port: the
oriented sum of the currents through every relocated parallel feedback
resistor/capacitor. The signs are derived from each audited branch's original
terminal order. At the inserted node, this sum must match the measured
ngspice current through the series injection source.

The CI gate checks this complex equality at every frequency point, not merely
that the source current is finite or non-zero. It records the maximum absolute
and relative KCL residual and the exact signed branch-current expression for
each of the eight ports. This provides a circuit-level check of source-current
orientation and feedback-branch accounting in the generated synthetic TIA.

This is still **not** a Tian return-ratio measurement: it does not create the
paired current-injection experiment, neutralize other coupled loops, prove the
all-loops-nulled base stable, or derive a return-ratio matrix. It validates
current continuity at the injected port only. The amplifier remains the
synthetic behavioral fixture, not a selected vendor model.

## Generic N-port ngspice basis-excitation reference

The reusable pair of two-port reference helpers has been generalized as
`generate_coupled_multi_loop_reference_decks()` and
`run_coupled_multi_loop_reference_analysis()`. The generator accepts a
finite square gain matrix and a same-sized positive pole-frequency matrix. It
creates one ngspice deck per injection port, excites one basis port at a time,
AC-nulls the other ports, and exports all returned-port phasors. The runner
assembles the complex N×N transfer matrix, compares every sample against the
declared first-order analytic transfer functions, and applies the general
Schur-complement decomposition in the caller-selected elimination order.

The integrated CI fixture currently uses a fully coupled 3×3 matrix with
non-zero off-diagonal terms. Three independent ngspice runs recover all nine
complex transfer entries over the same frequency grid. The measured matrix is
checked against the analytic matrix, and the product of sequential factors is
checked against `det(I + L)`. This exercises the N-port parser, basis-run
orchestration, matrix assembly and N-loop determinant bookkeeping in one
simulator-backed fixture.

The fixture is explicitly tagged
`measurement_kind = controlled_transfer_matrix`. Its returned matrix is
known by construction and comes from an abstract behavioral transfer network.
It is **not** extracted from the physical distributed-copper TIA, does not
prove the TIA's actual injection sources isolate independent loops, does not
verify sequential neutralization or a stable all-loops-nulled base, and does
not constitute Nyquist stability or hardware qualification. The next actual
TIA milestone remains to derive a circuit-specific N-port source/probe
placement, verify every paired experiment preserves the DC operating point and
remaining-loop terminations, and compare the measured matrix against an
independent circuit reference before interpreting its NDF.

## Parallel-cut diagnostic results (19 Dec 2026)

The integrated synthetic TESTAMP/distributed-copper characterization now executes
one independent high-resistance parallel-cut candidate for each of the eight
audited feedback ports. CI run #1146 (commit `7951aff9dc9ad5bdf64477c32a026eec9fdf1277`)
completed all eight diagnostic simulations. Under the harness's declared
operating-point tolerances, **0/8 candidates matched** the original circuit and
**8/8 exhibited a DC mismatch**. The report classifies mismatched candidates as
`dc_mismatch_observed_unqualified`; completed ngspice execution is not a
qualification pass.

This result falsifies the assumption that removing one parallel feedback R/C
branch and replacing it with a 2 GΩ restoration resistor plus a zero-DC voltage
source preserves the closed-loop operating point in this fixture. Do not use
that candidate for return-ratio extraction or infer its bias equality. The
separate series-injection experiment continues to pass its paired DC node and
unchanged-resistor-current comparisons, and its AC source current is checked
against the oriented feedback-branch KCL. That is still an independent
per-loop test, not sequential neutralization or a measured multi-loop return
ratio for the distributed TIA.

The next implementation gate is to derive a topology-specific parallel
injection/termination network whose DC equivalence is demonstrated by paired
ngspice runs and whose sequential neutralization is verified against actual
deck topology. Until then, the parallel-cut candidate remains diagnostic only;
no vendor device, physical amplifier, stability, or fabrication qualification
is claimed.


## Feedback-node coupling inventory export (19 Dec 2026)

CI now writes the complete topology audit to
`feedback_topology_audit.json` beside the vendor-network characterization
artifacts. The exported report includes the eight audited feedback ports and
the reduced passive coupling graph: resistor/source-short edges, the nulled
input-source inventory, and shortest passive paths between every pair of
feedback summing nodes. The characterization job checks that all
\(8(8-1)/2=28\) unordered node pairs have an audited path before accepting the
artifact.

This is a topology inventory for experiment design, not an electrical
transfer matrix. The graph omits the feedback branches, output loads and
op-amp internal models, and its paths do not provide coupling magnitude,
phase, loop independence, or termination validity. The next engineering step
is to use this exported inventory to derive candidate sequential injection and
neutralization source placements, then validate those placements against the
full SPICE deck with paired DC operating-point and remaining-loop termination
checks. No return-ratio or stability qualification is claimed by this export.

CI run [#1153](https://github.com/Singhom931/Neural2Silicon/actions/runs/50445266019)
passed on `f5d006fc7a2cf4be3d4f20f3d0cb8c8d34ed4e53`, including eight independent
series-injection DC comparisons and AC source/feedback-current KCL checks.
The parallel high-resistance cuts remain unqualified: 0/8 matched the baseline
DC operating point. The injected-port source-current sign reference passed in
both source orientations on a controlled parallel-RC fixture. All vendor
amplifier outputs remain synthetic-model evidence only.
