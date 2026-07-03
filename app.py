import joblib
import numpy as np
import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_performance_model.pkl"

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Student Performance Prediction System")
st.write("Predict final examination marks using Machine Learning.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Please run 'python train_model.py' first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.header("Enter Student Details")

attendance = st.slider("Attendance (%)", 0, 100, 80)
internal1 = st.slider("Internal Test 1 Marks", 0, 40, 30)
internal2 = st.slider("Internal Test 2 Marks", 0, 40, 30)
assignment = st.slider("Assignment Score", 0, 10, 7)
study_hours = st.slider("Daily Study Hours", 0, 12, 3)

if st.button("Predict Final Marks"):
    features = np.array([[attendance, internal1, internal2, assignment, study_hours]], dtype=float)
    prediction = float(model.predict(features)[0])

    st.success(f"Predicted Final Marks: {prediction:.2f}/100")

    if prediction >= 85:
        st.balloons()
        st.info("Excellent Performance")
    elif prediction >= 70:
        st.info("Good Performance")
    elif prediction >= 50:
        st.warning("Average Performance")
    else:
        st.error("Needs Improvement and Additional Guidance")
