"""Training, evaluation, and artifact export pipeline for SmartRail-AI."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features import (
    CATEGORICAL_COLS,
    NUMERICAL_COLS,
    build_preprocessor,
    extract_ui_metadata,
    prepare_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "public_transport_delays.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "delay_prediction_pipeline.joblib"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def load_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed train and test splits."""
    train_df = pd.read_csv(data_dir / "public_transport_train.csv")
    test_df = pd.read_csv(data_dir / "public_transport_test.csv")
    return train_df, test_df


def get_candidate_models(random_state: int = 42) -> dict:
    """Return baseline and candidate classification estimators."""
    return {
        "Dummy (Most Frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=random_state,
            n_jobs=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric="logloss",
        ),
    }


def evaluate_predictions(y_true, y_pred, y_prob) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _save_confusion_matrix(cm, model_name: str, output_path: Path) -> None:
    """Save confusion matrix heatmap PNG without altering global pyplot backend."""
    fig = Figure(figsize=(5, 4))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["On Time", "Delayed"],
        yticklabels=["On Time", "Delayed"],
        ax=ax,
    )
    ax.set_title(f"{model_name} — Holdout Test Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)


def train_and_evaluate(
    data_dir: Path = DEFAULT_DATA_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    selected_model: str | None = None,
    random_state: int = 42,
) -> dict:
    """Train candidate models, select and refit on train split, evaluate on test, and export artifacts."""
    train_df, test_df = load_splits(data_dir)

    X_full_train, y_full_train = prepare_features(train_df, include_target=True)
    X_test, y_test = prepare_features(test_df, include_target=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train,
        y_full_train,
        test_size=0.20,
        random_state=random_state,
        stratify=y_full_train,
    )

    candidates = get_candidate_models(random_state=random_state)
    rows = []
    pipelines = {}

    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(CATEGORICAL_COLS, NUMERICAL_COLS)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pipelines[name] = pipe

        val_pred = pipe.predict(X_val)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate_predictions(y_val, val_pred, val_prob)
        rows.append({"model": name, **metrics})

    comparison_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    if selected_model is not None:
        chosen_name = selected_model
    else:
        chosen_name = next(
            m for m in comparison_df["model"] if not m.startswith("Dummy")
        )

    best_pipe = Pipeline([
        ("preprocessor", build_preprocessor(CATEGORICAL_COLS, NUMERICAL_COLS)),
        ("model", get_candidate_models(random_state=random_state)[chosen_name]),
    ])
    best_pipe.fit(X_full_train, y_full_train)

    test_pred = best_pipe.predict(X_test)
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_pred, test_prob)
    cm = confusion_matrix(y_test, test_pred)

    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    _save_confusion_matrix(cm, chosen_name, reports_dir / "confusion_matrix.png")

    raw_df = pd.read_csv(DEFAULT_RAW_PATH) if DEFAULT_RAW_PATH.exists() else pd.concat([train_df, test_df], ignore_index=True)
    ui_metadata = extract_ui_metadata(raw_df)

    report_payload = {
        "dataset": "khushikyad001/public-transport-delays-with-weather-and-events",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "selected_model": chosen_name,
        "validation_comparison": comparison_df.to_dict(orient="records"),
        "holdout_test_metrics": test_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, test_pred, zero_division=0, output_dict=True
        ),
    }
    (reports_dir / "test_evaluation.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    bundle = {
        "pipeline": best_pipe,
        "model_name": chosen_name,
        "categorical_cols": CATEGORICAL_COLS,
        "numerical_cols": NUMERICAL_COLS,
        "ui_metadata": ui_metadata,
        "validation_comparison": comparison_df.to_dict(orient="records"),
        "holdout_test_metrics": test_metrics,
    }
    joblib.dump(bundle, model_path)
    return report_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("Selected model:", summary["selected_model"])
    print("Holdout test metrics:", summary["holdout_test_metrics"])
