"""Population Stability Index for numerical feature drift."""
import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI requires non-empty reference and current data")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    actual = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.clip(expected, 1e-6, None)
    actual = np.clip(actual, 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def calculate_feature_psi(reference, current, features, bins=10):
    return {
        feature: calculate_psi(reference[feature], current[feature], bins)
        for feature in features
    }
