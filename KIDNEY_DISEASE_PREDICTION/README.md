# Chronic Kidney Disease (CKD) Prediction Dashboard

An interactive Streamlit dashboard for predicting Chronic Kidney Disease (CKD) and managing saved patient records.

## Key Features
- **CKD Prediction**: Predicts CKD vs. Not CKD using patient clinical features and logs results to `predictions_log.csv`.
- **Dashboard Metrics**: Shows quick summary counts for total saved records, CKD cases, and Not CKD cases.
- **Search & Filter**: Filter records by prediction result or search by Patient ID, Patient Name, or Timestamp in chronological order.
- **Individual & Bulk Export**: Download all records as CSV or export an individual patient's report in `.csv` and `.txt` formats.

## How to Run
```bash
streamlit run app.py