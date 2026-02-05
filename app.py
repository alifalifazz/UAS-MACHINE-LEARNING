import streamlit as st
import numpy as np
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# PAGE CONFIG
st.set_page_config(
    page_title="Klasifikasi Anemia",
    layout="wide"
)

# SESSION STATE INIT
if "predicted" not in st.session_state:
    st.session_state.predicted = False

# LOAD MODEL
scaler = joblib.load("model/scaler.pkl")
lr_model = joblib.load("model/logistic_model.pkl")
xgb_model = joblib.load("model/xgboost_model.pkl")

# LOAD DATASET (UNTUK CONFUSION MATRIX)
df = pd.read_csv("dataset/anemia.csv")
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])

X = df.drop(columns=['Result'])
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scaling khusus Logistic Regression
X_test_scaled = scaler.transform(X_test)

# HEADER
st.title("🩸 Klasifikasi Anemia Berbasis Data Hematologi")
st.write(
    "Aplikasi ini menggunakan Machine Learning untuk mengklasifikasikan "
    "status anemia berdasarkan parameter hematologi."
)

st.markdown("---")

# LAYOUT 2 KOLOM
col1, col2 = st.columns([1, 1.3])

# KOLOM KIRI — INPUT
with col1:
    st.subheader("Input Data Pasien")

    gender = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
    hb = st.number_input("Hemoglobin (Hb)", min_value=0.0)
    mcv = st.number_input("MCV", min_value=0.0)
    mch = st.number_input("MCH", min_value=0.0)
    mchc = st.number_input("MCHC", min_value=0.0)

    model_choice = st.selectbox(
        "Pilih Model",
        ["XGBoost (Model Terbaik)", "Logistic Regression (Baseline)"]
    )

    predict_btn = st.button("Prediksi")

# KOLOM KANAN — HASIL
with col2:
    st.subheader("Hasil Prediksi & Visualisasi")

    # PREDIKSI (DISIMPAN KE STATE)
    if predict_btn:

        # VALIDASI MEDIS
        valid = True
        error_msg = ""

        if hb < 5 or hb > 20:
            valid = False
            error_msg = "Nilai Hemoglobin tidak realistis secara medis."
        elif mcv < 60 or mcv > 120:
            valid = False
            error_msg = "Nilai MCV tidak realistis secara medis."
        elif mch < 15 or mch > 40:
            valid = False
            error_msg = "Nilai MCH tidak realistis secara medis."
        elif mchc < 25 or mchc > 40:
            valid = False
            error_msg = "Nilai MCHC tidak realistis secara medis."

        if not valid:
            st.warning(error_msg)
            st.stop()

        gender_val = 0 if gender == "Perempuan" else 1
        input_data = np.array([[gender_val, hb, mch, mchc, mcv]])

        if model_choice.startswith("Logistic"):
            input_scaled = scaler.transform(input_data)
            prediction = lr_model.predict(input_scaled)[0]
            risk_anemia = lr_model.predict_proba(input_scaled)[0][1]
        else:
            prediction = xgb_model.predict(input_data)[0]
            risk_anemia = xgb_model.predict_proba(input_data)[0][1]

        # Simpan ke session state
        st.session_state.predicted = True
        st.session_state.prediction = prediction
        st.session_state.risk_anemia = risk_anemia
        st.session_state.model_choice = model_choice

    # TAMPILKAN HASIL
    if st.session_state.predicted:

        prediction = st.session_state.prediction
        risk_anemia = st.session_state.risk_anemia
        risk_non_anemia = 1 - risk_anemia
        model_choice = st.session_state.model_choice

        if prediction == 1:
            st.error("⚠️ Model memprediksi: ANEMIA")
        else:
            st.success("✅ Model memprediksi: TIDAK ANEMIA")

        st.write(f"**Risiko Anemia (berdasarkan model):** {risk_anemia * 100:.2f}%")
        st.write(f"**Kemungkinan Tidak Anemia:** {risk_non_anemia * 100:.2f}%")

        st.caption(
            "⚠️ Nilai ini merupakan estimasi model machine learning, "
            "bukan probabilitas klinis atau diagnosis medis."
        )

        # CONFUSION MATRIX
        show_cm = st.checkbox("Tampilkan Confusion Matrix")

        if show_cm:
            if model_choice.startswith("Logistic"):
                y_pred = lr_model.predict(X_test_scaled)
                cm = confusion_matrix(y_test, y_pred)
                title = "Confusion Matrix - Logistic Regression"
            else:
                y_pred = xgb_model.predict(X_test)
                cm = confusion_matrix(y_test, y_pred)
                title = "Confusion Matrix - XGBoost"

            fig, ax = plt.subplots()
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Tidak Anemia", "Anemia"]
            )
            disp.plot(ax=ax, cmap="Blues", colorbar=False)
            ax.set_title(title)

            st.pyplot(fig)
