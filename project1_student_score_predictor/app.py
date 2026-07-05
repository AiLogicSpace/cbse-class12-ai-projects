"""
app.py
------
Streamlit live-demo dashboard for the Student Exam Score Predictor.

Run:
    streamlit run app.py
(Make sure you have run generate_data.py and train_model.py first.)
"""

import os
import pickle

import pandas as pd
import streamlit as st

MODEL_PATH = "model.pkl"
DATA_PATH = "data/student_data.csv"

st.set_page_config(page_title="Student Exam Score Predictor", page_icon="📚")

st.title("📚 Student Exam Score Predictor")
st.caption("CBSE Class 12 AI (843) — Regression Project | AI Project Cycle Demo")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Please run `python generate_data.py` then `python train_model.py` first.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

st.subheader("🎯 Predict a Student's Exam Score")

col1, col2 = st.columns(2)
with col1:
    hours_studied = st.slider("Hours studied per day", 0.0, 10.0, 4.0, 0.5)
    attendance_percent = st.slider("Attendance (%)", 50.0, 100.0, 80.0, 1.0)
with col2:
    previous_score = st.slider("Previous exam score", 30.0, 95.0, 60.0, 1.0)
    sleep_hours = st.slider("Average sleep (hours/night)", 4.0, 9.0, 7.0, 0.5)

if st.button("🔮 Predict Exam Score", type="primary"):
    input_df = pd.DataFrame([{
        "hours_studied": hours_studied,
        "attendance_percent": attendance_percent,
        "previous_score": previous_score,
        "sleep_hours": sleep_hours,
    }])
    prediction = model.predict(input_df)[0]
    prediction = max(0, min(100, prediction))

    st.success(f"### Predicted Exam Score: {prediction:.1f} / 100")

    if prediction >= 85:
        st.info("Excellent predicted performance! 🌟")
    elif prediction >= 60:
        st.info("Good predicted performance. Keep it up!")
    else:
        st.warning("Predicted performance suggests more study hours / better sleep could help.")

st.divider()
st.subheader("📊 Explore the Training Data")
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    st.write(f"Dataset size: {len(df)} student records")
    st.dataframe(df.head(10))
    st.scatter_chart(df, x="hours_studied", y="exam_score")
else:
    st.info("Run generate_data.py to see the training dataset here.")
