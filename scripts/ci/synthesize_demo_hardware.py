n2s demo --output artifacts/demo
python -c "import numpy as np; np.save('artifacts/calibration.npy', np.random.default_rng(7).normal(size=(512,8)).astype(np.float32))"
n2s verilog-ir artifacts/demo/model.json artifacts/calibration.npy --module n2s_demo --output artifacts/verilog
n2s synthesize-verilog artifacts/verilog/model.sv --module n2s_demo --output artifacts/synthesis
