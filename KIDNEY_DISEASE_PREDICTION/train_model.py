
import pandas as pd
import numpy as np
import os
import joblib

import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Dataset load cheyyadam
data_path = os.path.join(
    "data", "chronic_kidney_disease.arff"
)

with open(data_path, "r", encoding="utf-8") as f:
    dataset = arff.load(f)

df = pd.DataFrame(
    dataset["data"],
    columns=[attr[0] for attr in dataset["attributes"]]
)

# ARFF dataset byte values convert into normal strings
for col in df.columns:
    df[col] = df[col].apply(
        lambda x: x.decode("utf-8")
        if isinstance(x, bytes) else x
    )

# Handle the Missing values 
df.replace(r"^\s*$", np.nan, regex=True, inplace=True)
df.dropna(inplace=True)

# Target column
target = "class"

if target not in df.columns:
    print("Target column not found.")
    print("Available columns:", df.columns.tolist())
    exit()

X = df.drop(columns=[target])
y = df[target]

# Categorical values convert into numbers 
for col in X.columns:
    if not pd.api.types.is_numeric_dtype(X[col]):
        X[col] = X[col].apply(
            lambda v: v.decode("utf-8").strip() if isinstance(v, bytes) else str(v).strip()
        )
        X[col] = LabelEncoder().fit_transform(X[col])

y = LabelEncoder().fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model training
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction and evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")

# Compare multiple models on the same split
candidates = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

print("\n--- Model Comparison ---")
for name, clf in candidates.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1_s = f1_score(y_test, preds, average="weighted", zero_division=0)
    print(f"{name:20s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Recall: {rec:.4f} | F1: {f1_s:.4f}")
# Model save 
joblib.dump(model, "kidney_model.pkl")

print("Model saved as kidney_model.pkl")
