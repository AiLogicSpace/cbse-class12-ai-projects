"""
app.py
------
Streamlit live-demo dashboard for the Disease Prediction System
(Breast Cancer Diagnosis Classifier).

For a clean viva demo, the 6 most diagnostically important features are
exposed as sliders; the remaining features are held at their dataset
mean values (a common, honest simplification for a classroom demo --
clearly explained in the CBSE logbook documentation).

Run:
    streamlit run app.py
(Make sure you have run train_model.py first.)
"""

import os
import pickle

import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

MODEL_PATH = "model.pkl"
FEATURE_NAMES_PATH = "feature_names.pkl"

st.set_page_config(page_title="Disease Prediction System", page_icon="🩺")

st.title("🩺 Disease Prediction System")
st.caption("CBSE Class 12 AI (843) — Classification Project | AI Project Cycle Demo")
st.caption("Dataset: Breast Cancer Wisconsin (Diagnostic) — for educational demonstration only, not a real medical diagnostic tool.")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please run `python train_model.py` first.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(FEATURE_NAMES_PATH, "rb") as f:
    feature_names = pickle.load(f)

data = load_breast_cancer()
full_df = pd.DataFrame(data.data, columns=data.feature_names)
mean_values = full_df.mean()

# The 6 features with the strongest influence on this dataset (used as interactive sliders)
KEY_FEATURES = [
    "worst radius", "worst perimeter", "worst concave points",
    "mean concave points", "worst area", "mean radius",
]

st.subheader("🎯 Enter Key Diagnostic Measurements")
st.caption("Remaining features are held at their dataset average for this simplified classroom demo.")

user_input = {}
cols = st.columns(2)
for i, feature in enumerate(KEY_FEATURES):
    col = cols[i % 2]
    min_val = float(full_df[feature].min())
    max_val = float(full_df[feature].max())
    default = float(mean_values[feature])
    user_input[feature] = col.slider(feature.title(), min_val, max_val, default)

if st.button("🔬 Predict Diagnosis", type="primary"):
    row = mean_values.copy()
    for feature, value in user_input.items():
        row[feature] = value
    input_df = pd.DataFrame([row])[feature_names]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    label = data.target_names[prediction]
    confidence = probability[prediction] * 100

    if label == "malignant":
        st.error(f"### Prediction: {label.upper()}  (confidence: {confidence:.1f}%)")
        st.caption("⚠️ Classroom demo only — not a real diagnosis. Always consult a qualified doctor.")
    else:
        st.success(f"### Prediction: {label.upper()}  (confidence: {confidence:.1f}%)")
        st.caption("⚠️ Classroom demo only — not a real diagnosis. Always consult a qualified doctor.")

st.divider()
st.subheader("📊 About the Dataset")
st.write(f"Total samples: {len(full_df)} | Features used by model: {len(feature_names)}")
st.write(f"Classes: {list(data.target_names)}")
st.bar_chart(pd.Series(data.target).value_counts().rename(index={0: "malignant", 1: "benign"}))
