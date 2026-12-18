# SmartRail-AI — Trip Delay Predictor

End-to-end machine learning pipeline and Streamlit application for predicting public transport trip delays from schedule, route, weather, congestion, and event features.

## Dataset

- **Source**: `khushikyad001/public-transport-delays-with-weather-and-events` (`data/raw/public_transport_delays.csv`, `2,000 × 24`)
- **Processed Splits**:
  - `data/processed/public_transport_train.csv` (`1,600 × 24`, 80% stratified)
  - `data/processed/public_transport_test.csv` (`400 × 24`, 20% stratified)
- **Target**: `delayed` (`1` when `actual_arrival_delay_min > 5`, so `actual_arrival_delay_min` is dropped during feature preparation to avoid target leakage).

## Project Structure

```text
SmartRail-AI/
├── app.py                              # Streamlit Trip Delay Predictor app
├── requirements.txt
├── data/
│   ├── raw/public_transport_delays.csv
│   └── processed/
│       ├── public_transport_train.csv
│       └── public_transport_test.csv
├── models/
│   └── delay_prediction_pipeline.joblib
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
├── reports/
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   └── test_evaluation.json
├── src/
│   ├── features.py                     # Feature preparation & ColumnTransformer
│   ├── train.py                        # Training, evaluation & artifact export
│   └── predict.py                      # Single-trip & batch inference helpers
└── tests/
    ├── test_app.py                     # Streamlit AppTest UI suite
    └── test_pipeline.py                # Data, feature & inference tests
```

## Quick Start

Run with the project's virtual environment (`.venv`) directly in PowerShell:

```powershell
# Train model and export reports/artifacts
.\.venv\Scripts\python.exe -m src.train

# Run automated tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Launch Streamlit app
.\.venv\Scripts\streamlit.exe run app.py
```

*(If creating a fresh environment on another machine: `python -m venv .venv`, activate it, run `pip install -r requirements.txt`, then run the commands above.)*

## Model Performance Note

On `public_transport_delays.csv` (400-row holdout test split), the selected `XGBoost` pipeline achieves **0.7400 accuracy** and **0.8506 F1** with **0.4378 ROC-AUC**. Because the source synthetic dataset has nearly uniform feature distributions once `actual_arrival_delay_min` is removed (5-fold CV ROC-AUC `0.470–0.475` across models), predictions remain close to the ~75% majority baseline.
