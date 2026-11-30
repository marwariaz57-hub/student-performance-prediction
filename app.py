from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "student_risk_model.joblib"
DATA_PATH = ROOT / "student_performance.csv"

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

st.title("🎓 Student Performance Prediction")
st.caption("A machine learning prototype for identifying students who may benefit from additional academic support.")

data = pd.read_csv(DATA_PATH)
c1, c2, c3 = st.columns(3)
c1.metric("Demonstration records", f"{len(data):,}")
c2.metric("Features used", "6")
c3.metric("Models compared", "4")

st.info(
    "This project uses a synthetic demonstration dataset. It is not real student data "
    "and should not be used to make decisions about actual students."
)

if not MODEL_PATH.exists():
    with st.spinner("Training machine learning models... Please wait."):
        result = subprocess.run(
            [sys.executable, str(ROOT / "train_model.py")],
            capture_output=True,
            text=True
        )

    if result.returncode != 0:
        st.error("Model training failed.")
        st.code(result.stderr)
        st.stop()

    st.success("Machine learning models trained successfully!")

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
model_name = bundle["model_name"]

st.subheader("Try a demonstration prediction")
st.write(f"Currently selected model: **{model_name}**")

with st.form("prediction_form"):
    left, right = st.columns(2)
    with left:
        attendance = st.slider("Attendance (%)", 30, 100, 75)
        study_hours = st.slider("Study hours per week", 0, 20, 6)
        previous_score = st.slider("Previous exam score", 0, 100, 65)
    with right:
        assignment_score = st.slider("Assignment score", 0, 100, 70)
        participation = st.slider("Class participation (0–10)", 0, 10, 5)
        absences = st.slider("Number of absences", 0, 30, 5)
    submitted = st.form_submit_button("Predict student risk", type="primary")

if submitted:
    sample = pd.DataFrame([{
        "attendance_percent": attendance,
        "study_hours_per_week": study_hours,
        "previous_exam_score": previous_score,
        "assignment_score": assignment_score,
        "class_participation": participation,
        "absence_count": absences,
    }])
    prediction = int(model.predict(sample)[0])
    probability = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(sample)[0][1])

    if prediction == 1:
        st.warning("Prediction: At-risk indicator detected")
        st.write("This example profile may benefit from a supportive check-in or additional academic resources.")
    else:
        st.success("Prediction: No at-risk indicator detected")
        st.write("The model did not flag this example profile as at risk.")

    if probability is not None:
        st.metric("Model-estimated risk probability", f"{probability:.1%}")

    st.caption("A prediction is uncertain and is not a judgement about a student's ability or potential.")

with st.expander("Explore the demonstration dataset"):
    st.dataframe(data.head(20), use_container_width=True)
    st.bar_chart(data["at_risk"].value_counts().sort_index())
