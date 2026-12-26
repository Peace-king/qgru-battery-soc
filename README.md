# Hybrid Quantum GRU for Battery State-of-Charge Estimation

A 4-qubit variational quantum circuit inside a GRU network, compared with a classical GRU
for estimating lithium-ion battery state of charge (SOC). Built with PyTorch and PennyLane.

## Model
- Input: 60 s windows of voltage, current and temperature (12 steps of 5 s).
- Two GRU layers (64 and 32 units), reduced to 4 values.
- Quantum layer: angle encoding (RY, RZ), 2 trainable layers, ring of CNOT gates, Pauli-Z readout.
- A small dense head predicts SOC.

The circuit runs on a simulator (`default.qubit`), not on quantum hardware.

## Data
Oxford Battery Degradation Dataset 1 (from the Oxford University Research Archive).
Download the `.mat` file yourself; it is not included here.
Cells 1-5 train, cell 6 validates, cells 7-8 test. Current is derived from the logged charge.

## Run
```
pip install -r requirements.txt
python qgru_soc.py Oxford_Battery_Degradation_Dataset_1.mat
```
Add `--seeds 42 123 2024` to average over several seeds. Training the quantum model on a CPU is slow.
