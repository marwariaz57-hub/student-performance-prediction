"""
Train and compare four classification models for student-risk prediction.
Run: python train_model.py
"""
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_PATH = ROOT / "student_risk_model.joblib"
OUTPUT_PATH = ROOT / "model_comparison.png"

FEATURES = [
    "attendance_percent",
    "study_hours_per_week",
    "previous_exam_score",
    "assignment_score",
    "class_participation",
    "absence_count",
]
TARGET = "at_risk"


def main():
    data = pd.read_csv(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=7, random_state=42,
            class_weight="balanced"
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    rows = []
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
        })
        trained[name] = model
        print(f"\n{name}")
        print(classification_report(y_test, predictions, zero_division=0))

    results = pd.DataFrame(rows).sort_values("F1-score", ascending=False)
    print("\nMODEL COMPARISON")
    print(results.to_string(index=False))

    best_name = results.iloc[0]["Model"]
    best_model = trained[best_name]
    joblib.dump({"model": best_model, "features": FEATURES, "model_name": best_name}, MODEL_PATH)

    ax = results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1), rot=15
    )
    ax.set_title("Student Risk Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=160)
    print(f"\nBest model by F1-score: {best_name}")
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved comparison chart to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
