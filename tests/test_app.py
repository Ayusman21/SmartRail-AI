"""Streamlit AppTest verification for SmartRail-AI Trip Delay Predictor."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app.py")


class TestStreamlitApp(unittest.TestCase):
    """Verify app rendering, single-trip prediction form, and batch sample scoring."""

    def test_app_renders_and_predicts(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()

        self.assertFalse(at.exception, f"App raised on initial load: {at.exception}")
        self.assertEqual(len(at.title), 1)
        self.assertIn("SmartRail-AI", at.title[0].value)

        # Verify route and station dropdowns show actual display names
        route_box = next(s for s in at.selectbox if s.label == "Route")
        origin_box = next(s for s in at.selectbox if s.label == "Origin Station")
        self.assertIn("New Delhi – Mumbai Central", route_box.options)
        self.assertIn("New Delhi (NDLS)", origin_box.options)

        # Submit the Single Trip Predictor form
        submit_btn = next(b for b in at.button if "Predict Delay" in b.label)
        submit_btn.click().run()
        self.assertFalse(at.exception, f"App raised after Predict Delay: {at.exception}")

        metric_labels = [m.label for m in at.metric]
        for expected in [
            "Predicted Status",
            "Delay Probability",
            "Risk Level",
            "Scheduled Duration",
        ]:
            self.assertIn(expected, metric_labels)

    def test_batch_sample_scoring(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()

        sample_btn = next(b for b in at.button if "Load Sample Test Trips" in b.label)
        sample_btn.click().run()
        self.assertFalse(at.exception, f"App raised on batch sample: {at.exception}")

        metrics_by_label = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics_by_label.get("Trips Scored"), "25")
        self.assertIn("Predicted Delayed", metrics_by_label)
        self.assertIn("Avg Delay Probability", metrics_by_label)


if __name__ == "__main__":
    unittest.main()
