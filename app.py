from __future__ import annotations
import os
import sys
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Accident Risk Prediction")
st.title("Accident Risk Prediction")
st.write("Enter road and environmental features to predict accident risk.")

REPO_ID = "selimyildirim18/Accident_Risk"
FILENAME = "model.pkl"

class accident_feature_engineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.d1 = {"night": 0, "dim": 1, "daylight": 2}
        self.d2 = {"clear": 0, "rainy": 2, "foggy": 2, "snowy": 3}

    @staticmethod
    def _norm(s: pd.Series) -> pd.Series:
        return s.astype(str).str.strip().str.lower()

    def fit(self, x: pd.DataFrame, y=None):
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        if "lighting" in x.columns:
            x["visibility_score"] = self._norm(x["lighting"]).map(self.d1).fillna(0).astype(float)
        if "weather" in x.columns:
            x["weather_risk_score"] = self._norm(x["weather"]).map(self.d2).fillna(0).astype(float)
        return x

@st.cache_resource
def load_model():
    try:
        sys.modules["__main__"].accident_feature_engineer = accident_feature_engineer
        model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None

with st.spinner("Loading model..."):
    model = load_model()

if model is not None:
    st.subheader("Road & Environment Features")
    col1, col2 = st.columns(2)

    with col1:
        road_type = st.selectbox("Road Type", ["highway", "residential", "urban", "rural"])
        n_lanes = st.number_input("Number of Lanes", 1, 10, 2)
        curvature = st.number_input("Curvature", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
        spd_lim = st.number_input("Speed Limit (km/h)", 10, 200, 60)
        lighting = st.selectbox("Lighting", ["daylight", "dim", "night"])
        weather = st.selectbox("Weather", ["clear", "rainy", "foggy", "snowy"])

    with col2:
        signs = st.selectbox("Road Signs Present", ["yes", "no"])
        pub_rd = st.selectbox("Public Road", ["yes", "no"])
        tod = st.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])
        holiday = st.selectbox("Holiday", ["yes", "no"])
        school = st.selectbox("School Season", ["yes", "no"])
        n_acc = st.number_input("Num Reported Accidents", 0, 1000, 0)

    if st.button("Predict Accident Risk"):
        X = pd.DataFrame([{
            "road_type": road_type,
            "num_lanes": n_lanes,
            "curvature": float(curvature),
            "speed_limit": spd_lim,
            "lighting": lighting,
            "weather": weather,
            "road_signs_present": signs == "yes",
            "public_road": pub_rd == "yes",
            "time_of_day": tod,
            "holiday": holiday == "yes",
            "school_season": school == "yes",
            "num_reported_accidents": n_acc
        }])

        pred = float(model.predict(X)[0])

        st.divider()
        st.subheader("Predicted Accident Risk")

        if pred < 0.33:
            st.success(f"**Low Risk: {pred:.2f}**")
        elif pred < 0.66:
            st.warning(f"**Medium Risk: {pred:.2f}**")
        else:
            st.error(f"**High Risk: {pred:.2f}**")

        st.metric("Accident Risk Score", f"{pred:.2f}")
