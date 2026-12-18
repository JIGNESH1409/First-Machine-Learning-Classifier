import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error

# ---------------------------------------------------------
# 1. Define the Prediction Problem
# ---------------------------------------------------------
# Objective: Predict whether a passenger survived the Titanic
# based on their class (pclass), sex, age, and fare.
# Target: survived | Features: pclass, sex, age, fare

# ---------------------------------------------------------
# 2. Load & Prepare the Data
# ---------------------------------------------------------
df = sns.load_dataset("titanic")[["survived", "pclass", "sex", "age", "fare"]].dropna()
df["sex"] = (df["sex"] == "female").astype(int)  # 1 = female, 0 = male

print(f"Prepared dataset shape: {df.shape}")
print(df.head())

X = df.drop(columns="survived")
y = df["survived"]

# ---------------------------------------------------------
# 3. Train/Test Split (80/20, stratified)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

# ---------------------------------------------------------
# 4. Baseline Model (Always predict most common outcome)
# ---------------------------------------------------------
baseline_accuracy = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline Accuracy (majority class): {baseline_accuracy:.4f} ({baseline_accuracy*100:.2f}%)")

# ---------------------------------------------------------
# 5. Train Decision Tree Classifier
# ---------------------------------------------------------
model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 6. Evaluate on the Test Set
# ---------------------------------------------------------
y_pred = model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nModel Accuracy (max_depth=4): {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Improvement over Baseline: +{(test_accuracy - baseline_accuracy)*100:.2f}%")

print("\n--- Confusion Matrix ---")
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"True Negatives (TN - Correctly predicted did not survive): {tn}")
print(f"False Positives (FP - Predicted survived, actually did not): {fp}")
print(f"False Negatives (FN - Predicted did not survive, actually survived): {fn}")
print(f"True Positives (TP - Correctly predicted survived): {tp}")

# Feature Importances
importances = dict(zip(X.columns, model.feature_importances_.round(3).tolist()))
print("\n--- Feature Importances ---")
for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
    print(f"{feat}: {imp:.3f}")

# ---------------------------------------------------------
# 7. Test Tree Depth & Overfitting (max_depth 1 to 12)
# ---------------------------------------------------------
depths = range(1, 13)
train_scores = []
test_scores = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, clf.predict(X_train)))
    test_scores.append(accuracy_score(y_test, clf.predict(X_test)))

plt.figure(figsize=(10, 5.5))
plt.plot(depths, train_scores, marker="o", linewidth=2, label="Training Accuracy", color="#1f77b4")
plt.plot(depths, test_scores, marker="s", linewidth=2, label="Test Accuracy", color="#ff7f0e")
plt.axhline(baseline_accuracy, linestyle="--", color="#7f7f7f", label=f"Baseline ({baseline_accuracy:.2f})")
plt.axvline(4, linestyle=":", color="#2ca02c", label="Chosen depth (max_depth=4)")

plt.title("Decision Tree Overfitting Analysis: Training vs. Test Accuracy", fontsize=13, fontweight="bold")
plt.xlabel("Tree Max Depth", fontsize=11)
plt.ylabel("Accuracy", fontsize=11)
plt.xticks(list(depths))
plt.ylim(0.55, 1.02)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig("overfitting_analysis.png", dpi=150)
print("\nSaved 'overfitting_analysis.png'.")
