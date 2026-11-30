# Student Performance Prediction

🚀 [OPEN LIVE APP] (https://marwa-student-performance.streamlit.app/)

A beginner-friendly machine learning project that explores academic indicators and predicts whether a student may be at risk of poor academic performance.

**Tech stack:** Python, Pandas, Scikit-learn, Matplotlib, Streamlit

## What this project does
- Loads and explores academic data
- Trains and compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting models
- Evaluates models using accuracy, precision, recall, F1-score, and a confusion matrix
- Provides an interactive Streamlit form for a demonstration prediction

## Dataset
`data/student_performance.csv` contains 1,200 **synthetic demonstration records**. It is generated for learning and portfolio demonstration, not collected from real students. The target column is `at_risk` (1 = at risk, 0 = not flagged as at risk).

Features:
- `attendance_percent`
- `study_hours_per_week`
- `previous_exam_score`
- `assignment_score`
- `class_participation`
- `absence_count`

## Run locally
1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Train and compare the models:

```bash
python train_model.py
```

6. Launch the interactive app:

```bash
streamlit run app.py
```

## Important note
This is an educational prototype, not a validated system for making decisions about real students. Predictions can be wrong and must never be used alone to label, punish, rank, or deny support to a student. Real deployment would require representative, consented data, privacy safeguards, bias testing, and human review.

## Suggested GitHub repository name
`student-performance-prediction`

## Suggested GitHub description
`A machine learning project that analyzes academic indicators and predicts students who may need additional academic support.`
