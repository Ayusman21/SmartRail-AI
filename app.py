"""SmartRail-AI — Streamlit Trip Delay Predictor Application."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.labels import format_route, format_station
from src.predict import load_model_bundle, predict_delay

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "delay_prediction_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "public_transport_test.csv"

st.set_page_config(
    page_title="SmartRail-AI | Trip Delay Predictor",
    page_icon="🚆",
    layout="wide",
)


@st.cache_resource
def get_bundle() -> dict:
    """Load the serialized model pipeline and UI metadata once."""
    return load_model_bundle(MODEL_PATH)


@st.cache_data
def load_reports() -> tuple[pd.DataFrame, dict]:
    """Load model comparison table and holdout test evaluation metrics."""
    comp_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    eval_json = json.loads((REPORTS_DIR / "test_evaluation.json").read_text(encoding="utf-8"))
    return comp_df, eval_json


def _scheduled_duration(dep_time: dt.time, arr_time: dt.time) -> int:
    """Calculate scheduled trip duration in minutes with midnight wrap."""
    dep_min = dep_time.hour * 60 + dep_time.minute
    arr_min = arr_time.hour * 60 + arr_time.minute
    return (arr_min - dep_min) % 1440


def main() -> None:
    bundle = get_bundle()
    ui_meta = bundle["ui_metadata"]
    categories = ui_meta["categories"]
    ranges = ui_meta["numeric_ranges"]

    st.title("SmartRail-AI — Trip Delay Predictor")

    tab_single, tab_batch, tab_perf = st.tabs(
        ["Single Trip Predictor", "Batch CSV Prediction", "Model Performance"]
    )

    with tab_single:
        st.subheader("Enter Trip, Weather & Event Details")
        with st.form("trip_prediction_form"):
            col_route, col_weather, col_events = st.columns(3)

            with col_route:
                st.markdown("**Route & Schedule**")
                transport_type = st.selectbox(
                    "Transport Type",
                    options=categories["transport_type"],
                    index=categories["transport_type"].index("Train")
                    if "Train" in categories["transport_type"]
                    else 0,
                )
                route_options = sorted(categories["route_id"], key=format_route)
                origin_options = sorted(categories["origin_station"], key=format_station)
                dest_options = sorted(categories["destination_station"], key=format_station)
                route_id = st.selectbox(
                    "Route",
                    options=route_options,
                    format_func=format_route,
                )
                origin_station = st.selectbox(
                    "Origin Station",
                    options=origin_options,
                    format_func=format_station,
                )
                destination_station = st.selectbox(
                    "Destination Station",
                    options=dest_options,
                    index=1 if len(dest_options) > 1 else 0,
                    format_func=format_station,
                )
                trip_date = st.date_input("Date", value=dt.date(2023, 1, 15))
                dep_time = st.time_input("Scheduled Departure", value=dt.time(8, 30))
                arr_time = st.time_input("Scheduled Arrival", value=dt.time(9, 15))
                dep_delay = st.slider(
                    "Departure Delay (min)",
                    min_value=int(ranges["actual_departure_delay_min"]["min"]),
                    max_value=int(ranges["actual_departure_delay_min"]["max"]),
                    value=int(ranges["actual_departure_delay_min"]["median"]),
                )
                season = st.selectbox("Season", options=categories["season"])

            with col_weather:
                st.markdown("**Weather Conditions**")
                weather_condition = st.selectbox(
                    "Weather Condition", options=categories["weather_condition"]
                )
                temperature_c = st.slider(
                    "Temperature (°C)",
                    min_value=float(ranges["temperature_C"]["min"]),
                    max_value=float(ranges["temperature_C"]["max"]),
                    value=float(round(ranges["temperature_C"]["median"], 1)),
                    step=0.5,
                )
                humidity_percent = st.slider(
                    "Humidity (%)",
                    min_value=int(ranges["humidity_percent"]["min"]),
                    max_value=int(ranges["humidity_percent"]["max"]),
                    value=int(ranges["humidity_percent"]["median"]),
                )
                wind_speed_kmh = st.slider(
                    "Wind Speed (km/h)",
                    min_value=int(ranges["wind_speed_kmh"]["min"]),
                    max_value=int(ranges["wind_speed_kmh"]["max"]),
                    value=int(ranges["wind_speed_kmh"]["median"]),
                )
                precipitation_mm = st.slider(
                    "Precipitation (mm)",
                    min_value=float(ranges["precipitation_mm"]["min"]),
                    max_value=float(ranges["precipitation_mm"]["max"]),
                    value=float(round(ranges["precipitation_mm"]["median"], 1)),
                    step=0.5,
                )

            with col_events:
                st.markdown("**Events, Congestion & Threshold**")
                event_type = st.selectbox(
                    "Event Type",
                    options=categories["event_type"],
                    index=categories["event_type"].index("None")
                    if "None" in categories["event_type"]
                    else 0,
                )
                event_attendance = st.number_input(
                    "Estimated Event Attendance",
                    min_value=0,
                    max_value=int(ranges["event_attendance_est"]["max"]),
                    value=0,
                    step=500,
                )
                congestion_index = st.slider(
                    "Traffic Congestion Index",
                    min_value=int(ranges["traffic_congestion_index"]["min"]),
                    max_value=int(ranges["traffic_congestion_index"]["max"]),
                    value=int(ranges["traffic_congestion_index"]["median"]),
                )
                holiday = st.checkbox("Public Holiday", value=False)
                peak_hour = st.checkbox("Peak Hour", value=True)
                threshold = st.slider(
                    "Decision Threshold",
                    min_value=0.10,
                    max_value=0.90,
                    value=0.50,
                    step=0.05,
                )

            submitted = st.form_submit_button("Predict Delay", type="primary")

        if submitted:
            payload = {
                "date": trip_date.strftime("%Y-%m-%d"),
                "time": dep_time.strftime("%H:%M:%S"),
                "transport_type": transport_type,
                "route_id": route_id,
                "origin_station": origin_station,
                "destination_station": destination_station,
                "scheduled_departure": dep_time.strftime("%H:%M:%S"),
                "scheduled_arrival": arr_time.strftime("%H:%M:%S"),
                "actual_departure_delay_min": dep_delay,
                "weather_condition": weather_condition,
                "temperature_C": temperature_c,
                "humidity_percent": humidity_percent,
                "wind_speed_kmh": wind_speed_kmh,
                "precipitation_mm": precipitation_mm,
                "event_type": event_type,
                "event_attendance_est": int(event_attendance),
                "traffic_congestion_index": congestion_index,
                "holiday": int(holiday),
                "peak_hour": int(peak_hour),
                "weekday": trip_date.weekday(),
                "season": season,
            }
            result = predict_delay(payload, bundle=bundle, threshold=threshold)[0]
            duration_min = _scheduled_duration(dep_time, arr_time)

            st.divider()
            st.caption(
                f"{transport_type} | {format_route(route_id)} | "
                f"{format_station(origin_station)} → {format_station(destination_station)}"
            )
            m1, m2, m3, m4 = st.columns(4)
            status_label = "Delayed (> 5 min)" if result["is_delayed"] == 1 else "On Time (<= 5 min)"
            m1.metric("Predicted Status", status_label)
            m2.metric("Delay Probability", f"{result['delay_probability'] * 100:.1f}%")
            m3.metric("Risk Level", result["risk_level"])
            m4.metric("Scheduled Duration", f"{duration_min} min")
            st.progress(min(max(result["delay_probability"], 0.0), 1.0))

    with tab_batch:
        st.subheader("Batch Predictions from CSV")
        st.write(
            "Upload a CSV matching the `public_transport_delays.csv` input columns, "
            "or run a sample from the holdout test split."
        )

        col_up, col_sample = st.columns([2, 1])
        with col_up:
            uploaded_file = st.file_uploader("Upload Trip CSV", type=["csv"])
        with col_sample:
            batch_threshold = st.slider(
                "Batch Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                key="batch_threshold",
            )
            use_test_sample = st.button("Load Sample Test Trips (25 rows)")

        batch_df = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_test_sample and TEST_SPLIT_PATH.exists():
            batch_df = pd.read_csv(TEST_SPLIT_PATH).head(25)

        if batch_df is not None:
            display_df = batch_df.reset_index(drop=True).copy()
            if "route_id" in display_df.columns:
                display_df["route_name"] = display_df["route_id"].map(format_route)
            if "origin_station" in display_df.columns:
                display_df["origin_station_name"] = display_df["origin_station"].map(format_station)
            if "destination_station" in display_df.columns:
                display_df["destination_station_name"] = display_df["destination_station"].map(
                    format_station
                )
            preds = pd.DataFrame(predict_delay(batch_df, bundle=bundle, threshold=batch_threshold))
            output_df = pd.concat([display_df, preds], axis=1)

            b1, b2, b3 = st.columns(3)
            b1.metric("Trips Scored", len(output_df))
            b2.metric("Predicted Delayed", int(output_df["is_delayed"].sum()))
            b3.metric("Avg Delay Probability", f"{output_df['delay_probability'].mean() * 100:.1f}%")

            st.dataframe(output_df.head(50))
            csv_bytes = output_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predictions CSV",
                data=csv_bytes,
                file_name="trip_delay_predictions.csv",
                mime="text/csv",
            )

    with tab_perf:
        st.subheader("Model Validation & Holdout Test Results")
        comp_df, eval_json = load_reports()
        holdout = eval_json["holdout_test_metrics"]

        st.warning(
            "Dataset Limitation: In `public_transport_delays.csv`, `delayed` equals `1` when "
            "`actual_arrival_delay_min > 5`. Once that leakage column is removed, the remaining "
            "synthetic features have near-uniform distributions across classes, so models stay "
            "near the ~75% majority baseline (ROC-AUC ≈ 0.44–0.47)."
        )

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Accuracy", f"{holdout['accuracy']:.4f}")
        p2.metric("Precision", f"{holdout['precision']:.4f}")
        p3.metric("Recall", f"{holdout['recall']:.4f}")
        p4.metric("F1 Score", f"{holdout['f1']:.4f}")
        p5.metric("ROC-AUC", f"{holdout['roc_auc']:.4f}")

        col_tbl, col_cm = st.columns([1.2, 1])
        with col_tbl:
            st.markdown("**Validation Comparison (320 rows)**")
            st.dataframe(comp_df.round(4))
        with col_cm:
            cm_path = REPORTS_DIR / "confusion_matrix.png"
            if cm_path.exists():
                st.image(str(cm_path), caption=f"{eval_json['selected_model']} Holdout Confusion Matrix")


if __name__ == "__main__":
    main()
