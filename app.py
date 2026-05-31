import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Student Grade Predictor",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------
# DARK CSS
# ---------------------------
st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.metric-box {
    background-color: #1f2937;
    padding: 15px;
    border-radius: 10px;
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    background-color: #1f2937;
    border: 2px solid #00ff88;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# CREATE DATASET IF MISSING
# ---------------------------
if not os.path.exists("student_data.csv"):

    np.random.seed(42)

    rows = 200

    assignment = np.random.randint(40, 100, rows)
    attendance = np.random.randint(50, 100, rows)
    quiz = np.random.randint(35, 100, rows)

    final_grade = (
        assignment * 0.4 +
        attendance * 0.3 +
        quiz * 0.3 +
        np.random.normal(0, 3, rows)
    )

    dataset = pd.DataFrame({
        "Assignment_Avg": assignment,
        "Attendance": attendance,
        "Quiz_Avg": quiz,
        "Final_Grade": final_grade.round(1)
    })

    dataset.to_csv(
        "student_data.csv",
        index=False
    )

# ---------------------------
# LOAD DATA
# ---------------------------
data = pd.read_csv("student_data.csv")

X = data[
    [
        "Assignment_Avg",
        "Attendance",
        "Quiz_Avg"
    ]
]

y = data["Final_Grade"]

# ---------------------------
# TRAIN MODEL
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ---------------------------
# METRICS
# ---------------------------
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

# ---------------------------
# TITLE
# ---------------------------
st.title("🎓 Student Grade Predictor")

st.write(
    "Predict final grades using Assignment Marks, Attendance and Quiz Scores."
)

# ---------------------------
# SIDEBAR INPUTS
# ---------------------------
st.sidebar.header("📚 Student Inputs")

assignment = st.sidebar.number_input(
    "Assignment Marks",
    min_value=0,
    max_value=100,
    value=75
)

attendance = st.sidebar.number_input(
    "Attendance %",
    min_value=0,
    max_value=100,
    value=80
)

quiz = st.sidebar.number_input(
    "Quiz Marks",
    min_value=0,
    max_value=100,
    value=70
)

# ---------------------------
# METRIC CARDS
# ---------------------------
st.subheader("📊 Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric(
    "R² Score",
    round(r2, 3)
)

c2.metric(
    "MAE",
    round(mae, 2)
)

c3.metric(
    "RMSE",
    round(rmse, 2)
)

# ---------------------------
# GRAPH
# ---------------------------
st.subheader("📈 Actual vs Predicted")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    y_test.values,
    label="Actual Grades"
)

ax.plot(
    predictions,
    label="Predicted Grades"
)

ax.legend()

st.pyplot(fig)

# ---------------------------
# PREDICT BUTTON
# ---------------------------
if st.button("🚀 Predict Grade"):

    result = model.predict(
        [[
            assignment,
            attendance,
            quiz
        ]]
    )[0]

    if result >= 90:
        grade = "A"
        emoji = "🌟"

    elif result >= 75:
        grade = "B"
        emoji = "👍"

    elif result >= 60:
        grade = "C"
        emoji = "📘"

    else:
        grade = "D"
        emoji = "⚠"

    st.markdown(
        f"""
        <div class='result-box'>
        <h2>Predicted Score</h2>
        <h1>{result:.2f}</h1>
        <h2>{emoji} Grade {grade}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    report = pd.DataFrame({
        "Assignment_Marks": [assignment],
        "Attendance": [attendance],
        "Quiz_Marks": [quiz],
        "Predicted_Score": [round(result, 2)],
        "Grade": [grade]
    })

    csv = report.to_csv(
        index=False
    )

    st.download_button(
        label="⬇ Download Prediction Report",
        data=csv,
        file_name="prediction_report.csv",
        mime="text/csv"
    )

# ---------------------------
# DATASET PREVIEW
# ---------------------------
with st.expander("📋 View Training Dataset"):
    st.dataframe(data.head(20))