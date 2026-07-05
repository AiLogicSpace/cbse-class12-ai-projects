"""
train_model.py
----------------
Trains a classification model to predict whether a tumor is Benign or
Malignant based on diagnostic measurements, for the CBSE Class 12 AI
"Disease Prediction System" project (Classification).

Uses the Breast Cancer Wisconsin (Diagnostic) dataset, a well-known
public dataset for teaching medical ML classification, built directly
into scikit-learn (no internet download needed, works fully offline).

Run:
    python train_model.py
"""

import pickle

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split

MODEL_PATH = "model.pkl"
FEATURE_NAMES_PATH = "feature_names.pkl"


def main():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target  # 0 = malignant, 1 = benign

    print(f"Dataset shape: {X.shape}")
    print(f"Classes: {dict(zip(data.target_names, [0, 1]))}")
    print(f"Class balance: {pd.Series(y).value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\n--- Evaluation Metrics (Test Set) ---")
    print(f"Accuracy  : {acc:.3f}")
    print(f"Precision : {prec:.3f}")
    print(f"Recall    : {rec:.3f}")
    print(f"F1 Score  : {f1:.3f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # Top feature importances (useful for viva explanation)
    importances = pd.Series(model.feature_importances_, index=data.feature_names)
    print("\nTop 5 most important features:")
    print(importances.sort_values(ascending=False).head(5))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(FEATURE_NAMES_PATH, "wb") as f:
        pickle.dump(list(data.feature_names), f)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
