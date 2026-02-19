"""
Binary classification (fraud detection) using the Qomputing Simulator only.
https://pypi.org/project/qomputing/

VQC with ZZ-style feature map and real-amplitude ansatz; COBYLA training.
"""
import argparse
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.optimize import minimize

try:
    from qomputing import QuantumCircuit, run
except ImportError as e:
    raise ImportError(
        "This repo uses the Qomputing Simulator only. Install: pip install qomputing. See https://pypi.org/project/qomputing/"
    ) from e

_BASE = Path(__file__).resolve().parent
PI = np.pi
N_FEATURES = 4
N_ANSATZ_PARAMS = 8


def _apply_ry(qc: QuantumCircuit, angle: float, qubit: int) -> None:
    qc.ry(qubit, angle)


def _apply_rz(qc: QuantumCircuit, angle: float, qubit: int) -> None:
    qc.rz(qubit, angle)


def load_or_generate_data(csv_path: Path | None = None, n_samples: int = 200):
    """Load dataset from CSV or generate synthetic data. Path is relative to this folder."""
    path = csv_path or _BASE / "data" / "fraud_sample.csv"
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        X = df.drop(columns=["is_fraud"]).values
        y = df["is_fraud"].values
        return X, y
    from generate_fraud_data import generate_fraud_dataset, scale_for_quantum
    path.parent.mkdir(parents=True, exist_ok=True)
    X_raw, y = generate_fraud_dataset(n_samples=n_samples, fraud_ratio=0.25)
    X = scale_for_quantum(X_raw)
    df = pd.DataFrame(X, columns=["amount_norm", "hour_norm", "velocity_norm", "merchant_risk_norm"])
    df["is_fraud"] = y
    df.to_csv(path, index=False)
    print(f"Generated and saved {path}")
    return X, y


def _zz_feature_map_and_ansatz(x: np.ndarray, weights: np.ndarray) -> QuantumCircuit:
    qc = QuantumCircuit(N_FEATURES, N_FEATURES)
    x_clip = np.clip(x, 0.0, 1.0)
    for _ in range(2):
        for i in range(N_FEATURES):
            qc.h(i)
        for i in range(N_FEATURES):
            _apply_rz(qc, -4.0 * x_clip[i], i)
        for i in range(N_FEATURES - 1):
            angle = 2.0 * (PI - x_clip[i]) * (PI - x_clip[i + 1])
            qc.cx(i, i + 1)
            _apply_rz(qc, angle, i + 1)
            qc.cx(i, i + 1)
    for r in range(2):
        for i in range(N_FEATURES):
            _apply_ry(qc, weights[r * N_FEATURES + i], i)
        for i in range(N_FEATURES - 1):
            qc.cx(i, i + 1)
    qc.measure([0], [0])
    return qc


def _get_p1(result) -> float:
    probs = getattr(result, "probabilities", None)
    if probs is not None and hasattr(probs, "__len__"):
        probs = np.asarray(probs).ravel()
        n = len(probs)
        if n == 2:
            return float(probs[1])
        if n >= 16:
            return float(np.sum(probs[n // 2 :]))
    counts = getattr(result, "counts", None)
    if counts is None:
        counts = getattr(result, "get_counts", lambda: {})()
    total = sum(counts.values())
    if total == 0:
        return 0.0
    p1 = sum(
        cnt for k, cnt in counts.items()
        if (isinstance(k, str) and len(k) >= 1 and k[0] == "1") or (isinstance(k, int) and (k & 1))
    )
    return p1 / total


def _forward_batch(X: np.ndarray, weights: np.ndarray, shots: int = 0) -> np.ndarray:
    return np.array([
        _get_p1(run(_zz_feature_map_and_ansatz(X[i], weights), shots=shots))
        for i in range(len(X))
    ])


def _loss(weights: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    p1 = _forward_batch(X, weights, shots=0)
    p1 = np.clip(p1, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1))


def _predict(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    p1 = _forward_batch(X, weights, shots=0)
    return (p1 >= 0.5).astype(int)


def main(save_results: bool = False):
    out = StringIO()
    def log(s: str = ""):
        print(s)
        out.write(s + "\n")

    log("=" * 60)
    log("Quantum Fraud Detection (Qomputing Simulator only)")
    log("=" * 60)

    X, y = load_or_generate_data()
    if X.shape[1] > N_FEATURES:
        X = X[:, :N_FEATURES]
    scaler = MinMaxScaler(feature_range=(0, 1))
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    log(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")
    log(f"Fraud in train: {y_train.sum()}, in test: {y_test.sum()}")

    rng = np.random.default_rng(42)
    w0 = rng.uniform(-0.5, 0.5, size=N_ANSATZ_PARAMS)

    log("\nTraining (COBYLA, max 100 iterations)...")
    res = minimize(_loss, w0, args=(X_train, y_train), method="COBYLA", options={"maxiter": 100})
    weights_opt = res.x
    log("Training done.")

    y_pred = _predict(X_test, weights_opt)
    acc = accuracy_score(y_test, y_pred)
    log("\n" + "=" * 60)
    log("Results")
    log("=" * 60)
    log(f"Test accuracy: {acc:.4f}")
    log("\nClassification report:")
    log(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))
    log("Confusion matrix:")
    log(str(confusion_matrix(y_test, y_pred)))

    if save_results:
        results_dir = _BASE / "results"
        results_dir.mkdir(exist_ok=True)
        path = results_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path.write_text(out.getvalue(), encoding="utf-8")
        print(f"\nResults saved to {path}")

    return weights_opt, X_test, y_test, y_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud detection VQC (Qomputing Simulator only)")
    parser.add_argument("--save-results", action="store_true", help="Save run output to results/")
    args = parser.parse_args()
    main(save_results=args.save_results)
