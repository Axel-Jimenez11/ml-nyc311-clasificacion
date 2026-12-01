import joblib
import pandas as pd
import streamlit as st

from src.config import CAT_FEATURES, MODELS_DIR, NUM_FEATURES
from src.data_io import Dataset

WEEKDAYS = {"Lunes": "Monday", "Martes": "Tuesday", "Miércoles": "Wednesday", "Jueves": "Thursday",
            "Viernes": "Friday", "Sábado": "Saturday", "Domingo": "Sunday"}

st.set_page_config(page_title="NYC 311: cierre en 24 h")
st.title("¿Se cerrará la solicitud en menos de 24 horas?")


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "modelo_final.joblib")


@st.cache_data
def load_options():
    df = Dataset().load_df_target()
    columns = ["complaint_type", "borough", "open_data_channel_type", "location_type"]
    return {column: sorted(df[column].dropna().unique()) for column in columns}


if not (MODELS_DIR / "modelo_final.joblib").exists():
    st.error("No existe el modelo entrenado. Ejecuta primero: python train.py")
    st.stop()

model = load_model()
options = load_options()

complaint_type = st.selectbox("Tipo de solicitud", options["complaint_type"])
borough = st.selectbox("Distrito", options["borough"])
channel = st.selectbox("Canal de registro", options["open_data_channel_type"])
location_type = st.selectbox("Tipo de ubicación", options["location_type"])
weekday = st.selectbox("Día de la semana", list(WEEKDAYS))
hour = st.slider("Hora de registro", 0, 23, 12)

if st.button("Predecir"):
    row = pd.DataFrame([{
        "hour": hour, "complaint_type": complaint_type, "borough": borough,
        "open_data_channel_type": channel, "location_type": location_type,
        "weekday": WEEKDAYS[weekday],
    }])[NUM_FEATURES + CAT_FEATURES]
    probability = model.predict_proba(row)[0, 1]
    st.metric("Probabilidad de cierre en menos de 24 h", f"{probability:.1%}")
    if probability >= 0.5:
        st.success("Se espera que se cierre en menos de 24 horas.")
    else:
        st.warning("Se espera que tarde más de 24 horas.")