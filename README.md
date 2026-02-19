# Quantum Machine Learning with Qomputing

A small collection of **simple quantum machine learning (QML) examples**. Every example uses the **[Qomputing Simulator](https://pypi.org/project/qomputing/)**.

Each problem lives in its own folder so you can add similar projects in new folders and keep the repo tidy.

---

## One folder per example

```
qml/
├── README.md
├── requirements.txt
├── fraud_detection/          # Example: binary classification
│   ├── README.md
│   ├── quantum_fraud_detection.py
│   ├── generate_fraud_data.py
│   ├── data/
│   └── results/
└── (your_folder)/            # Add your own: e.g. sentiment_classification/, qaoa_demo/, ...
    ├── README.md
    ├── your_script.py
    ├── data/
    └── results/
```

**Run an example:** from repo root (with venv active), e.g.:

```bash
python fraud_detection/quantum_fraud_detection.py
```

Or `cd fraud_detection` and `python quantum_fraud_detection.py`.

---

## Qomputing Simulator only

This repo uses the **Qomputing Simulator only** for quantum execution. No Qiskit, Cirq, or other backends in the example code.

- Install: `pip install qomputing`
- Docs: [PyPI — qomputing](https://pypi.org/project/qomputing/)

---

## Setup

```bash
git clone <this-repo>
cd qml
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Open for contribution

We welcome **simple QML projects** in the same style:

- **Add a new folder** with your problem (e.g. another classifier, QAOA-style task, or small demo). Use **Qomputing Simulator only**. Include a short README, script(s), and `data/` and `results/`.
- **Solve similar problems** — use an existing folder as a template; same structure, new task or dataset.
- **Improve the repo** — clearer docs, more sample results, tests.

**How to contribute:** Open an issue to propose an idea, or fork and open a pull request. Keep each example self-contained and runnable. Prefer one main script per example and Python 3.9+ with minimal deps.
