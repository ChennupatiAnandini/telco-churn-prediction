"""
Telco Customer Churn Prediction
Dataset: IBM Telco Customer Churn
         https://www.kaggle.com/datasets/blastchar/telco-customer-churn
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f"Dataset shape: {df.shape}")
    print(f"Churn rate: {df['Churn'].value_counts(normalize=True)['Yes']*100:.1f}%\n")
    return df


# ─────────────────────────────────────────────
# 2. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df):
    # Drop customerID — not useful for prediction
    df = df.drop(columns=["customerID"])

    # TotalCharges has spaces — convert to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Encode target variable
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Encode all categorical columns
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    return df


# ─────────────────────────────────────────────
# 3. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
def plot_eda(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Churn distribution
    df["Churn"].value_counts().plot(kind="bar", ax=axes[0], color=["#2ecc71", "#e74c3c"])
    axes[0].set_title("Churn Distribution")
    axes[0].set_xticklabels(["No Churn", "Churn"], rotation=0)
    axes[0].set_ylabel("Count")

    # Tenure vs Churn
    df.groupby("Churn")["tenure"].mean().plot(kind="bar", ax=axes[1], color=["#2ecc71", "#e74c3c"])
    axes[1].set_title("Avg Tenure by Churn")
    axes[1].set_xticklabels(["No Churn", "Churn"], rotation=0)
    axes[1].set_ylabel("Months")

    # Monthly charges vs Churn
    df.groupby("Churn")["MonthlyCharges"].mean().plot(kind="bar", ax=axes[2], color=["#2ecc71", "#e74c3c"])
    axes[2].set_title("Avg Monthly Charges by Churn")
    axes[2].set_xticklabels(["No Churn", "Churn"], rotation=0)
    axes[2].set_ylabel("USD")

    plt.tight_layout()
    plt.savefig("eda_plots.png", dpi=150)
    plt.show()
    print("EDA plots saved to eda_plots.png\n")


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df):
    # Avg monthly spend over lifetime
    df["avg_spend_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)

    # High value customer flag
    df["high_value"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    return df


# ─────────────────────────────────────────────
# 5. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────
def train_and_evaluate(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    results = {}

    # Logistic Regression
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, lr_preds),
        "roc_auc":  roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    }

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, rf_preds),
        "roc_auc":  roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    }

    # Print results
    print("=" * 45)
    print(f"{'Model':<25} {'Accuracy':>8} {'ROC-AUC':>8}")
    print("=" * 45)
    for model_name, metrics in results.items():
        print(f"{model_name:<25} {metrics['accuracy']*100:>7.2f}% {metrics['roc_auc']:>8.4f}")
    print("=" * 45)

    # Detailed report for best model (Random Forest)
    print("\nDetailed Report — Random Forest:")
    print(classification_report(y_test, rf_preds, target_names=["No Churn", "Churn"]))

    # Feature importance
    feature_names = df.drop(columns=["Churn"]).columns
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    top10 = importances.nlargest(10)

    plt.figure(figsize=(8, 5))
    top10.sort_values().plot(kind="barh", color="#3498db")
    plt.title("Top 10 Feature Importances — Random Forest")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    print("Feature importance plot saved to feature_importance.png")

    return rf, scaler


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Telco Customer Churn Prediction ===\n")

    df = load_data("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = preprocess(df)
    plot_eda(df)
    df = engineer_features(df)
    model, scaler = train_and_evaluate(df)

    print("\nDone. Model trained and evaluated successfully.")
