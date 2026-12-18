"""Shared feature engineering and preprocessing utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "delayed"
ID_COLS = ["trip_id"]
LEAKAGE_COLS = ["actual_arrival_delay_min"]
RAW_TIME_COLS = ["date", "time", "scheduled_departure", "scheduled_arrival"]

CATEGORICAL_COLS = [
    "transport_type",
    "route_id",
    "origin_station",
    "destination_station",
    "weather_condition",
    "event_type",
    "season",
]

NUMERICAL_COLS = [
    "actual_departure_delay_min",
    "temperature_C",
    "humidity_percent",
    "wind_speed_kmh",
    "precipitation_mm",
    "event_attendance_est",
    "traffic_congestion_index",
    "holiday",
    "peak_hour",
    "weekday",
    "has_event",
    "month",
    "day",
    "dep_hour",
    "dep_minute",
    "arr_hour",
    "arr_minute",
    "scheduled_duration_min",
]


def _parse_hhmmss(series: pd.Series) -> pd.Series:
    """Parse HH:MM:SS or HH:MM time strings into datetimes."""
    parsed = pd.to_datetime(series, format="%H:%M:%S", errors="coerce")
    missing_mask = parsed.isna()
    if missing_mask.any():
        parsed = parsed.fillna(
            pd.to_datetime(series[missing_mask], format="%H:%M", errors="coerce")
        )
    return parsed


def prepare_features(
    df: pd.DataFrame, include_target: bool = True
) -> tuple[pd.DataFrame, pd.Series] | pd.DataFrame:
    """Engineer calendar/schedule features and drop identifiers and target leakage."""
    work = df.copy()

    if "event_type" in work.columns:
        work["event_type"] = work["event_type"].fillna("None").astype(str)
    else:
        work["event_type"] = "None"
    work["has_event"] = (work["event_type"] != "None").astype(int)

    parsed_date = pd.to_datetime(work.get("date"), errors="coerce")
    work["month"] = parsed_date.dt.month.fillna(1).astype(int)
    work["day"] = parsed_date.dt.day.fillna(1).astype(int)
    if "weekday" not in work.columns or work["weekday"].isna().any():
        work["weekday"] = parsed_date.dt.weekday.fillna(0).astype(int)

    dep_dt = _parse_hhmmss(work.get("scheduled_departure", pd.Series("00:00:00", index=work.index)))
    arr_dt = _parse_hhmmss(work.get("scheduled_arrival", pd.Series("00:00:00", index=work.index)))

    work["dep_hour"] = dep_dt.dt.hour.fillna(0).astype(int)
    work["dep_minute"] = dep_dt.dt.minute.fillna(0).astype(int)
    work["arr_hour"] = arr_dt.dt.hour.fillna(0).astype(int)
    work["arr_minute"] = arr_dt.dt.minute.fillna(0).astype(int)

    dep_total_min = work["dep_hour"] * 60 + work["dep_minute"]
    arr_total_min = work["arr_hour"] * 60 + work["arr_minute"]
    work["scheduled_duration_min"] = (arr_total_min - dep_total_min) % 1440

    drop_cols = ID_COLS + LEAKAGE_COLS + RAW_TIME_COLS + [TARGET_COL]
    X = work.drop(columns=drop_cols, errors="ignore")

    ordered_cols = [c for c in CATEGORICAL_COLS + NUMERICAL_COLS if c in X.columns]
    X = X[ordered_cols]

    if include_target:
        if TARGET_COL not in work.columns:
            raise KeyError(f"Target column '{TARGET_COL}' not found in dataframe.")
        y = work[TARGET_COL].astype(int).copy()
        return X, y
    return X


def build_preprocessor(
    categorical_cols: list[str] | None = None,
    numerical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for categorical encoding and scaling."""
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_COLS
    num_cols = numerical_cols if numerical_cols is not None else NUMERICAL_COLS
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
            (
                "numerical",
                StandardScaler(),
                num_cols,
            ),
        ],
        remainder="drop",
    )


def extract_ui_metadata(df: pd.DataFrame) -> dict:
    """Extract sorted category lists and numeric ranges for downstream Streamlit UI forms."""
    X_prepared = prepare_features(df, include_target=False)
    categories = {
        col: sorted(X_prepared[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_COLS
        if col in X_prepared.columns
    }
    numeric_ranges = {}
    for col in NUMERICAL_COLS:
        if col in X_prepared.columns:
            numeric_ranges[col] = {
                "min": float(X_prepared[col].min()),
                "max": float(X_prepared[col].max()),
                "median": float(X_prepared[col].median()),
            }
    return {
        "categories": categories,
        "numeric_ranges": numeric_ranges,
        "feature_columns": CATEGORICAL_COLS + NUMERICAL_COLS,
    }
