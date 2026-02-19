# Fraud detection (binary classification)

Binary classification example using the **Qomputing Simulator only** ([qomputing](https://pypi.org/project/qomputing/)). VQC with ZZ-style feature map and real-amplitude ansatz; COBYLA training.

## Run

From this folder:

```bash
python quantum_fraud_detection.py
python quantum_fraud_detection.py --save-results   # save output to results/
```

From repo root (with venv activated):

```bash
python fraud_detection/quantum_fraud_detection.py
```

## Data

- `data/fraud_sample.csv` — synthetic dataset (or generated on first run).
- Generate manually: `python generate_fraud_data.py`

## Contents

- `quantum_fraud_detection.py` — main script
- `generate_fraud_data.py` — data generation
- `data/` — dataset
- `results/` — run outputs
