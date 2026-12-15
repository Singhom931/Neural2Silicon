# Caravel macro hardening

Generate the trained-model RTL into `examples/caravel/build/n2s_generated/`:

~~~bash
n2s verilog-ir path/to/model.json path/to/calibration.npy --module n2s_core --output examples/caravel/build/n2s_generated
python -m openlane --dockerized --flow Classic examples/caravel/openlane/n2s_caravel_user_project/config.json
~~~

The 100 ns clock is an initial conservative assumption from the existing experiment, not a measured product frequency. Replace it with the actual Wishbone interface timing before final STA.

Harden this macro first. Its LEF, GDS, Liberty, gate-level Verilog and extracted min/nom/max SPEF must then be integrated by the fixed Caravel `user_project_wrapper` flow. The output layout files referenced there are generated artifacts, not placeholder files.
