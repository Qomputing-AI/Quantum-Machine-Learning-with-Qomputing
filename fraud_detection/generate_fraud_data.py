"""
Generate a synthetic fraud detection dataset for this example.
Data lives in this folder: data/fraud_sample.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

_BASE = Path(__file__).resolve().parent


def generate_fraud_dataset(n_samples: int = 200, fraud_ratio: float = 0.25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    legit_amount = rng.uniform(10, 200, n_legit)
    legit_hour = rng.normal(14, 4, n_legit).clip(0, 24)
    legit_velocity = rng.poisson(3, n_legit).astype(float)
    legit_merchant_risk = rng.beta(2, 5, n_legit)

    fraud_amount = rng.uniform(150, 2000, n_fraud)
    fraud_hour = rng.choice([0, 1, 2, 3, 4, 5, 22, 23], n_fraud).astype(float) + rng.uniform(-0.5, 0.5, n_fraud)
    fraud_velocity = rng.poisson(15, n_fraud).astype(float)
    fraud_merchant_risk = rng.beta(5, 2, n_fraud)

    amount = np.concatenate([legit_amount, fraud_amount])
    hour = np.concatenate([legit_hour, fraud_hour])
    velocity = np.concatenate([legit_velocity, fraud_velocity])
    merchant_risk = np.concatenate([legit_merchant_risk, fraud_merchant_risk])

    X = np.column_stack([amount, hour, velocity, merchant_risk])
    y = np.array([0] * n_legit + [1] * n_fraud)
    idx = rng.permutation(n_samples)
    X, y = X[idx], y[idx]
    return X, y


def scale_for_quantum(X: np.ndarray) -> np.ndarray:
    X_min, X_max = X.min(axis=0), X.max(axis=0)
    X_max[X_max == X_min] = 1
    return (X - X_min) / (X_max - X_min)


if __name__ == "__main__":
    data_dir = _BASE / "data"
    data_dir.mkdir(exist_ok=True)
    csv_path = data_dir / "fraud_sample.csv"
    X, y = generate_fraud_dataset(n_samples=200, fraud_ratio=0.25)
    X_scaled = scale_for_quantum(X)
    df = pd.DataFrame(
        X_scaled,
        columns=["amount_norm", "hour_norm", "velocity_norm", "merchant_risk_norm"]
    )
    df["is_fraud"] = y
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}: {len(df)} rows, {y.sum()} fraud, {len(y) - y.sum()} legitimate")
    print(df.head(10))
