# Industrial Predictive Maintenance System

A professional Streamlit dashboard for industrial condition monitoring, historical failure analysis, machine failure-risk prediction, and maintenance decision support.

## Important Dataset Note

The supplied `industrial data.csv` is a retail Superstore dataset (orders, sales, quantity, profit), not an industrial sensor dataset. It does not contain real temperature, vibration, pressure, operating-hours, machine-ID, or failure-label columns.

The application therefore:

- Uses existing fields such as Product ID, Sub-Category, Sales, Quantity, Discount, and Profit as the source for a **transparent analytical demo**.
- Generates deterministic demonstration temperature, vibration, pressure, and operating-hours proxies.
- Generates a stress-based historical failure proxy because a valid real failure target is unavailable.
- Clearly warns users inside the dashboard that these values are not operational sensor readings.

For real deployment, replace `industrial data.csv` with machine records containing real sensor readings and a leakage-free historical failure target.

## Features

- Factory overview and KPI monitoring
- Machine and sensor monitoring
- Interactive data analytics and filters
- Temperature, vibration, pressure, and operating-hours trends
- Failure-risk distribution and sensor correlation
- Decision Tree and Random Forest classification
- Low, Medium, and High risk categories
- Probability gauge and maintenance recommendations
- Model comparison, confusion matrix, and feature importance

## Project Structure

```text
industrial data website/
├── industrial data.csv
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── reports/
│   ├── cleaned_industrial_data.csv
│   ├── model_comparison.csv
│   └── model_report.json
└── models/
    ├── decision_tree.joblib
    └── random_forest.joblib
```

## Installation

From this project directory:

```powershell
py -m pip install -r requirements.txt
```

## Train the Models

```powershell
py train_model.py
```

## Run the Dashboard

```powershell
py -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Risk Thresholds

The dashboard is based on the Random Forest estimated probability of the historical failure-risk class:

- **Low Risk:** probability below 35%
- **Medium Risk:** probability from 35% to below 65%
- **High Risk:** probability of 65% or greater

These thresholds are decision-support categories and must not be interpreted as guaranteed failure predictions.

## Evaluation

The training pipeline uses an 75/25 stratified split and reports:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification report
- Feature importance

For predictive maintenance, recall and precision should be considered alongside operational maintenance costs.
