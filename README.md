# Project 04: First Machine Learning Classifier (Titanic Survival)

A supervised machine learning project using **Python** and **Scikit-Learn** to train and evaluate a Decision Tree classifier predicting passenger survival on the Titanic.

## Problem Definition
Predict whether a Titanic passenger survived (`survived`) based on their passenger class (`pclass`), sex (`sex`), age (`age`), and ticket fare (`fare`).

## Requirements Covered
- **Train/Test Split:** Split the cleaned dataset 80/20 using `train_test_split` with `stratify=y` and `random_state=42`.
- **Baseline Comparison:** Calculated majority-class baseline accuracy to benchmark model performance.
- **Model Training:** Trained a `DecisionTreeClassifier(max_depth=4, random_state=42)` on the training set only.
- **Evaluation Metrics:** Reported **Accuracy**, **Mean Squared Error (MSE)**, **Confusion Matrix** (with TN, FP, FN, TP breakdown), and **Feature Importances**.
- **Overfitting Analysis:** Evaluated `max_depth` from `1` to `12` and generated `overfitting_analysis.png` comparing training vs. test accuracy.

## How to Run
1. Install dependencies:
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn
