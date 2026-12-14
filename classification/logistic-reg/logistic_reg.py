import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)

def load_and_scale_data():
    """Loads the Breast Cancer dataset and applies stratified splitting and scaling."""
    print("--> Loading Breast Cancer Wisconsin dataset...")
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target

    # stratify=y preserves the exact ratio of malignant/benign cases in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling is essential for Logistic Regression regularization (L2 penalty by default)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, data.target_names

def train_logistic_model(X_train, y_train):
    """Trains a regularized Logistic Regression classifier."""
    print("--> Training Logistic Regression classifier...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_and_plot(model, X_test, y_test, target_names):
    """Evaluates classification metrics and saves the Confusion Matrix plot."""
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    prec = precision_score(y_test, predictions)
    rec = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print("\n================ DAY 1 LOGISTIC REGRESSION METRICS ================")
    print(f" Accuracy:  {acc:.4f}")
    print(f" Precision: {prec:.4f}  (Quality of positive predictions)")
    print(f" Recall:    {rec:.4f}  (Ability to catch all positive cases)")
    print(f" F1-Score:  {f1:.4f}  (Harmonic balance of Precision & Recall)")
    print("===================================================================")

    # Generate and save Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=target_names, cmap="Blues", ax=ax
    )
    plt.title("Day 1 Logistic Regression: Confusion Matrix")
    plt.tight_layout()
    plt.savefig("classification/day1_logistic/confusion_matrix.png")
    print("--> Plot saved: classification/day1_logistic/confusion_matrix.png")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, target_names = load_and_scale_data()
    model = train_logistic_model(X_train, y_train)
    evaluate_and_plot(model, X_test, y_test, target_names)