"""Turns job facts into the number matrix the neural networks read."""
import numpy as np
import pandas as pd
from config import CARGO_TYPES

NUMERIC = ["night_share", "rain", "hours_margin", "years_experience", "violations_3yr", "miles"]
COLUMNS = NUMERIC + [f"cargo_{c}" for c in CARGO_TYPES]


def to_matrix(df: pd.DataFrame) -> np.ndarray:
    """Numeric features as-is, cargo as one-hot columns (one column per cargo type)."""
    X = df[NUMERIC].astype(float).to_numpy()
    onehot = np.stack([(df["cargo"] == c).astype(float).to_numpy() for c in CARGO_TYPES], axis=1)
    return np.hstack([X, onehot])


def row_to_matrix(features: dict) -> np.ndarray:
    return to_matrix(pd.DataFrame([features]))
