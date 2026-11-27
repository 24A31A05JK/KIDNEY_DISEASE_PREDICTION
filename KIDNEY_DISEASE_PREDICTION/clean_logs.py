import os
import pandas as pd

log_path = "predictions_log.csv"

if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
    df = pd.read_csv(log_path, on_bad_lines="skip")
    if not df.empty and {"patient_id", "patient_name", "prediction"}.issubset(df.columns):
        df["_key_id"] = df["patient_id"].astype(str).str.strip()
        df["_key_name"] = df["patient_name"].astype(str).str.strip()
        df["_key_pred"] = df["prediction"].astype(str).str.strip()

        cleaned_df = df.drop_duplicates(subset=["_key_id", "_key_name", "_key_pred"], keep="first")
        cleaned_df = cleaned_df.drop(columns=["_key_id", "_key_name", "_key_pred"]).reset_index(drop=True)
        cleaned_df.to_csv(log_path, index=False)
        print("Duplicates removed. Total records:", len(cleaned_df))