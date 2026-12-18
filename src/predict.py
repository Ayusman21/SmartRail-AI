"""Inference helpers for batch evaluation and Streamlit integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import prepare_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "delay_prediction_pipeline.joblib"


def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the serialized model pipeline and UI metadata bundle."""
    return joblib.load(model_path)


def _risk_band(probability: float) -> str:
    """Map delay probability to a human-readable risk band."""
    if probability >= 0.70:
        return "High"
    if probability >= 0.45:
        return "Medium"
    return "Low"


def predict_delay(
    input_data: dict[str, Any] | pd.DataFrame,
    bundle: dict[str, Any] | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Predict delay probability and class for one trip dict or a DataFrame of trips."""
    loaded = bundle if bundle is not None else load_model_bundle(model_path)
    pipeline = loaded["pipeline"]

    df = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()
    X = prepare_features(df, include_target=False)

    probs = pipeline.predict_proba(X)[:, 1]
    results = []
    for prob in probs:
        prob_val = float(prob)
        results.append({
            "delay_probability": prob_val,
            "is_delayed": int(prob_val >= threshold),
            "risk_level": _risk_band(prob_val),
        })
    return results
