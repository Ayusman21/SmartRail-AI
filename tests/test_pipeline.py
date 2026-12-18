"""End-to-end tests for SmartRail-AI feature preparation, splits, model artifact, and inference."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from src.features import CATEGORICAL_COLS, NUMERICAL_COLS, prepare_features
from src.labels import (
    ROUTE_DISPLAY_NAMES,
    STATION_DISPLAY_NAMES,
    format_route,
    format_station,
)
from src.predict import load_model_bundle, predict_delay

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "delay_prediction_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"


class TestSmartRailPipeline(unittest.TestCase):
    """Verify data splits, feature engineering, saved model bundle, and inference."""

    def test_splits_exist_and_disjoint(self) -> None:
        raw_df = pd.read_csv(DATA_DIR / "raw" / "public_transport_delays.csv")
        train_df = pd.read_csv(DATA_DIR / "processed" / "public_transport_train.csv")
        test_df = pd.read_csv(DATA_DIR / "processed" / "public_transport_test.csv")

        self.assertEqual(len(raw_df), 2000)
        self.assertEqual(len(train_df), 1600)
        self.assertEqual(len(test_df), 400)

        overlap = set(train_df["trip_id"]).intersection(set(test_df["trip_id"]))
        self.assertEqual(len(overlap), 0)
        self.assertAlmostEqual(train_df["delayed"].mean(), test_df["delayed"].mean(), places=2)

    def test_prepare_features_no_leakage_and_midnight_wrap(self) -> None:
        sample = pd.DataFrame([
            {
                "trip_id": "T99999",
                "date": "2023-01-15",
                "time": "23:50:00",
                "transport_type": "Train",
                "route_id": "Route_1",
                "origin_station": "Station_1",
                "destination_station": "Station_2",
                "scheduled_departure": "23:50:00",
                "scheduled_arrival": "00:10:00",
                "actual_departure_delay_min": 4,
                "actual_arrival_delay_min": 25,
                "weather_condition": "Rain",
                "temperature_C": 15.0,
                "humidity_percent": 80,
                "wind_speed_kmh": 15,
                "precipitation_mm": 5.0,
                "event_type": None,
                "event_attendance_est": 0,
                "traffic_congestion_index": 50,
                "holiday": 0,
                "peak_hour": 0,
                "weekday": 6,
                "season": "Winter",
                "delayed": 1,
            }
        ])

        X, y = prepare_features(sample, include_target=True)
        self.assertEqual(list(X.columns), CATEGORICAL_COLS + NUMERICAL_COLS)
        self.assertNotIn("actual_arrival_delay_min", X.columns)
        self.assertNotIn("trip_id", X.columns)
        self.assertNotIn("delayed", X.columns)
        self.assertEqual(X["event_type"].iloc[0], "None")
        self.assertEqual(int(X["has_event"].iloc[0]), 0)
        self.assertEqual(int(X["scheduled_duration_min"].iloc[0]), 20)
        self.assertEqual(int(y.iloc[0]), 1)
        self.assertEqual(int(X.isna().sum().sum()), 0)

    def test_saved_model_and_reports_exist_and_predict(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), "Saved model bundle missing")
        self.assertTrue((REPORTS_DIR / "model_comparison.csv").exists())
        self.assertTrue((REPORTS_DIR / "test_evaluation.json").exists())
        self.assertTrue((REPORTS_DIR / "confusion_matrix.png").exists())

        report = json.loads((REPORTS_DIR / "test_evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["train_rows"], 1600)
        self.assertEqual(report["test_rows"], 400)

        bundle = load_model_bundle(MODEL_PATH)
        self.assertIn("ui_metadata", bundle)
        self.assertEqual(len(bundle["ui_metadata"]["categories"]["transport_type"]), 4)

        single_trip = {
            "date": "2023-01-15",
            "time": "08:30:00",
            "transport_type": "Train",
            "route_id": "Route_3",
            "origin_station": "Station_1",
            "destination_station": "Station_10",
            "scheduled_departure": "08:30:00",
            "scheduled_arrival": "09:15:00",
            "actual_departure_delay_min": 5,
            "weather_condition": "Rain",
            "temperature_C": 18.0,
            "humidity_percent": 75,
            "wind_speed_kmh": 20,
            "precipitation_mm": 8.5,
            "event_type": "Festival",
            "event_attendance_est": 10000,
            "traffic_congestion_index": 70,
            "holiday": 0,
            "peak_hour": 1,
            "weekday": 6,
            "season": "Winter",
        }
        single_out = predict_delay(single_trip, bundle=bundle)
        self.assertEqual(len(single_out), 1)
        self.assertGreaterEqual(single_out[0]["delay_probability"], 0.0)
        self.assertLessEqual(single_out[0]["delay_probability"], 1.0)
        self.assertIn(single_out[0]["is_delayed"], (0, 1))
        self.assertIn(single_out[0]["risk_level"], ("Low", "Medium", "High"))

        test_df = pd.read_csv(DATA_DIR / "processed" / "public_transport_test.csv").head(10)
        batch_out = predict_delay(test_df, bundle=bundle)
        self.assertEqual(len(batch_out), 10)

    def test_display_labels_cover_all_routes_and_stations(self) -> None:
        raw_df = pd.read_csv(DATA_DIR / "raw" / "public_transport_delays.csv")
        routes = set(raw_df["route_id"].unique())
        stations = set(raw_df["origin_station"].unique()).union(
            set(raw_df["destination_station"].unique())
        )

        self.assertEqual(routes, set(ROUTE_DISPLAY_NAMES.keys()))
        self.assertEqual(stations, set(STATION_DISPLAY_NAMES.keys()))
        self.assertEqual(len(set(ROUTE_DISPLAY_NAMES.values())), len(routes))
        self.assertEqual(len(set(STATION_DISPLAY_NAMES.values())), len(stations))
        self.assertEqual(format_route("Route_1"), ROUTE_DISPLAY_NAMES["Route_1"])
        self.assertEqual(format_station("Station_1"), STATION_DISPLAY_NAMES["Station_1"])


if __name__ == "__main__":
    unittest.main()
