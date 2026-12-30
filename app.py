import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

model = joblib.load("heart_disease_model.pkl")

st.title("❤️ Heart Disease Prediction")
st.write("Aplikasi prediksi risiko penyakit jantung berbasis Machine Learning.")

st.info("Masukkan data berikut untuk mendapatkan hasil prediksi.")

features = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

labels = {
    "age": "Usia",
    "sex": "Jenis Kelamin (1 = Laki-laki, 0 = Perempuan)",
    "cp": "Tipe Nyeri Dada (0-3)",
    "trestbps": "Tekanan Darah Istirahat",
    "chol": "Kolesterol",
    "fbs": "Gula Darah Puasa",
    "restecg": "Hasil EKG",
    "thalach": "Detak Jantung Maksimum",
    "exang": "Angina akibat Olahraga",
    "oldpeak": "Oldpeak",
    "slope": "Slope",
    "ca": "Jumlah Pembuluh Darah",
    "thal": "Thal"
}

values = {}

for feature in features:
    values[feature] = st.number_input(
        labels[feature],
        value=0.0,
        step=1.0
    )

if st.button("Prediksi Sekarang"):
    data = pd.DataFrame([values], columns=features)

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    st.subheader("Hasil Prediksi")

    if prediction == 1:
        st.error("Model mengindikasikan adanya risiko penyakit jantung.")
    else:
        st.success("Model tidak mengindikasikan penyakit jantung.")

    st.write(f"Skor probabilitas kelas positif: {probability:.2%}")

    st.caption(
        "Hasil ini merupakan prediksi model penelitian, "
        "bukan diagnosis medis."
    )
