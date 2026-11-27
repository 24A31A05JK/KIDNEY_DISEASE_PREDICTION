from datetime import datetime
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CKD Prediction", page_icon="🩺", layout="wide")
st.title("🩺 Chronic Kidney Disease (CKD) Prediction")
st.write("Enter patient details to predict Chronic Kidney Disease.")

loaded = joblib.load("kidney_model.pkl")

if isinstance(loaded, dict):
    model = loaded.get("model")
    features = loaded.get("features")
else:
    model = loaded
    features = None

defaults = {
    "age": 48.0, "bp": 80.0, "sg": 1.02, "al": 1.0, "su": 0.0,
    "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
    "bgr": 121.0, "bu": 36.0, "sc": 1.2, "sod": 138.0, "pot": 4.4,
    "hemo": 15.0, "pcv": 44.0, "wbcc": 7800.0, "rbcc": 5.2,
    "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
}

cat_maps = {
    "rbc": {"normal": 1, "abnormal": 0},
    "pc": {"normal": 1, "abnormal": 0},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1},
}

if not features:
    features = list(defaults.keys())

inputs = {}
cols = st.columns(3)

for i, feat in enumerate(features):
    with cols[i % 3]:
        if feat in cat_maps:
            opts = list(cat_maps[feat].keys())
            default_val = defaults.get(feat, opts[0])
            idx = opts.index(default_val) if default_val in opts else 0
            choice = st.selectbox(feat.upper(), opts, index=idx)
            inputs[feat] = cat_maps[feat][choice]
        else:
            inputs[feat] = st.number_input(feat.upper(), value=float(defaults.get(feat, 0.0)))
patient_id = st.text_input("Patient ID", placeholder="e.g., PT-001")
patient_name = st.text_input("Patient Name", placeholder="Enter patient name")
if st.button("Predict", type="primary"):
    df_input = pd.DataFrame([inputs])[features]
    prediction = int(model.predict(df_input)[0])

    now = datetime.now()
    auto_id = f"PT-{now.strftime('%H%M%S')}"
    clean_id = patient_id.strip() if patient_id.strip() else auto_id
    clean_name = patient_name.strip() if patient_name.strip() else "Anonymous"
    timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")

    log_df = df_input.copy()
    log_df.insert(0, "timestamp", timestamp_str)
    log_df.insert(0, "patient_name", clean_name)
    log_df.insert(0, "patient_id", clean_id)
    log_df["prediction"] = "CKD" if prediction == 0 else "Not CKD"
    pred_label = "CKD" if prediction == 0 else "Not CKD"
    log_df["prediction"] = pred_label
    log_path = "predictions_log.csv"
    already_logged = False
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        existing_df = pd.read_csv(log_path, on_bad_lines="skip")
        if not existing_df.empty and {"patient_id", "patient_name", "prediction"}.issubset(existing_df.columns):
            matched = existing_df[
                (existing_df["patient_id"].astype(str).str.strip() == str(clean_id).strip())
                & (existing_df["patient_name"].astype(str).str.strip() == str(clean_name).strip())
                & (existing_df["prediction"].astype(str).str.strip() == str(pred_label).strip())
            ]
            if not matched.empty:
                already_logged = True

    if not already_logged:
        log_df.to_csv(
            log_path,
            mode="a",
            header=not os.path.exists(log_path),
            index=False,
        )

    st.divider()
    if prediction == 0:
        st.error("⚠️ Prediction: CKD (Chronic Kidney Disease) Detected")
    else:
        st.success("✅ Prediction: Not CKD (Normal)")
st.divider()
st.subheader("Saved Predictions History")

log_path = "predictions_log.csv"

if os.path.exists(log_path):
    history_df = pd.read_csv(log_path, on_bad_lines="skip")
    total_records = len(history_df)
    ckd_count = int((history_df["prediction"] == "CKD").sum()) if "prediction" in history_df.columns else 0
    not_ckd_count = int((history_df["prediction"] == "Not CKD").sum()) if "prediction" in history_df.columns else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Saved Records", total_records)
    m2.metric("CKD Positive", ckd_count)
    m3.metric("Not CKD (Normal)", not_ckd_count)


    # Filter saved records by prediction result
    filter_choice = st.selectbox(
        "Filter by Prediction Result:",
        ["All", "CKD", "Not CKD"],
        key="history_filter",
    )

    if filter_choice != "All":
        display_df = history_df[history_df["prediction"] == filter_choice]
    else:
        display_df = history_df
search_query = st.text_input(
        "Search by Patient ID, Name, or Date/Time:",
        placeholder="Search ID, name, or timestamp...",
        key="history_search",
    )
if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            display_df["patient_id"].astype(str).str.lower().str.contains(q, na=False)
            | display_df["patient_name"].astype(str).str.lower().str.contains(q, na=False)
            | display_df["timestamp"].astype(str).str.lower().str.contains(q, na=False)
        )
        display_df = display_df[mask]
    
    # Display latest records at the top
st.dataframe(display_df, width="stretch")

st.caption(f"Total Saved Records: {len(history_df)}")

with open(log_path, "rb") as f:
        st.download_button(
            label="Download All Records (CSV)",
            data=f,
            file_name="predictions_log.csv",
            mime="text/csv",
            key="download_history_csv",
        )

st.divider()
st.subheader("Download Individual Patient Report")

if not display_df.empty:
        record_options = [
            (f"{row['patient_id']} | {row['patient_name']} | {row['timestamp']}", idx)
            for idx, row in display_df.iterrows()
        ]

        selected_label = st.selectbox(
            "Select a record to download:",
            [item[0] for item in record_options],
            key="individual_record_select",
        )

        selected_idx = dict(record_options)[selected_label]
        row_data = display_df.loc[selected_idx]
        single_csv = pd.DataFrame([row_data]).to_csv(index=False).encode("utf-8")

        report_lines = [
            "CKD PREDICTION REPORT",
            f"Patient ID   : {row_data['patient_id']}",
            f"Patient Name : {row_data['patient_name']}",
            f"Timestamp    : {row_data['timestamp']}",
            f"Prediction   : {row_data['prediction']}",
            "-" * 36,
        ] + [
            f"{col}: {row_data[col]}"
            for col in display_df.columns
            if col not in ["patient_id", "patient_name", "timestamp", "prediction"]
        ]

        report_text = "\n".join(report_lines).encode("utf-8")
        raw_id = str(row_data["patient_id"]).strip() if pd.notna(row_data["patient_id"]) and str(row_data["patient_id"]).strip() else f"record_{selected_idx}"
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw_id)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Patient CSV",
                data=single_csv,
                file_name=f"{safe_id}_report.csv",
                mime="text/csv",
                key="download_single_csv",
            )
        with col2:
            st.download_button(
                "Download Text Report (.txt)",
                data=report_text,
                file_name=f"{safe_id}_report.txt",
                mime="text/plain",
                key="download_single_txt",
            )

if os.path.exists("predictions_log.csv") and os.path.getsize("predictions_log.csv") > 0:
    _del_df = pd.read_csv("predictions_log.csv", on_bad_lines="skip")
    if not _del_df.empty:
        st.subheader("Delete Record")
        _del_choices = [
            f"{i} | {r.get('patient_id', '')} | {r.get('patient_name', '')} | {r.get('timestamp', '')}"
            for i, r in _del_df.iterrows()
        ]
        _picked = st.selectbox("Choose a record to delete", _del_choices, key="del_rec_box")
        if st.button("Delete Record", key="del_rec_btn"):
            _idx = int(_picked.split(" | ")[0])
            _del_df.drop(index=_idx).reset_index(drop=True).to_csv("predictions_log.csv", index=False)
            st.rerun()
else:
     st.info("No matching records found.")

st.info("No saved predictions yet. Enter values above and click Predict.")