from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_PATH = Path(__file__).with_name("data.csv")
FEATURES = ["Study_Hours", "Attendance", "Previous_Score"]
LABELS = ["Fail", "Pass"]


def clean_data(raw):
    """Prepare the dashboard without changing the raw rows used for training."""
    df = raw[["Student_ID", *FEATURES, "Result"]].copy()
    if df["Student_ID"].isna().any() or not df["Student_ID"].is_unique:
        raise ValueError("Each student needs a unique ID.")
    if not df["Result"].dropna().isin(LABELS).all():
        raise ValueError("Use Pass or Fail for recorded results.")
    if df["Result"].nunique() < 2:
        raise ValueError("Training needs both Pass and Fail examples.")

    missing = df.isna().sum()
    for feature in FEATURES:
        values = pd.to_numeric(df[feature], errors="raise").astype(float)
        limit = 24 if feature == "Study_Hours" else 100
        if values.isna().all() or not values.dropna().between(0, limit).all():
            raise ValueError(f"{feature} needs recorded values between 0 and {limit}.")
        # Only fill numeric inputs for display. Unknown results stay unknown.
        df[feature] = values.fillna(values.median())

    hours, attendance, score = np.mean(df[FEATURES].to_numpy(), axis=0)
    stats = {
        "total": len(df),
        "passed": int(df["Result"].eq("Pass").sum()),
        "failed": int(df["Result"].eq("Fail").sum()),
        "avg_study_hours": hours,
        "avg_attendance": attendance,
        "avg_previous_score": score,
    }
    return df, missing, stats


def train_model(df):
    # Evaluate only recorded outcomes and learn medians from the training split.
    labeled = df.dropna(subset=["Result"])
    X_train, X_test, y_train, y_test = train_test_split(
        labeled[FEATURES], labeled["Result"], test_size=0.2, random_state=42
    )
    if y_train.nunique() < 2 or X_train.isna().all().any():
        raise ValueError("The training split needs both results and data for each input.")
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        LogisticRegression(max_iter=1000),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    report = classification_report(y_test, predictions, labels=LABELS, zero_division=0, output_dict=True)

    def predict_student(study_hours, attendance, prev_score):
        student = pd.DataFrame([[study_hours, attendance, prev_score]], columns=FEATURES)
        return str(model.predict(student)[0])

    return "LogisticRegression", accuracy, matrix, report, predict_student


def load_and_train(path=DATA_PATH):
    raw = pd.read_csv(path)
    # Keep dashboard medians separate from the training pipeline.
    return clean_data(raw), train_model(raw)
