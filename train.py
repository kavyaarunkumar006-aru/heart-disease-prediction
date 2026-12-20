"""
Train and evaluate the heart disease models.

Run:  python train.py

What it does
1. Loads the UCI Cleveland heart disease data from data/heart.csv
2. Cleans it (drops the 6 rows with missing values, makes the target yes/no)
3. Splits it into 80% training and 20% test data (stratified, fixed seed)
4. Trains three models: Logistic Regression, a pruned Decision Tree, Random Forest
5. Evaluates each with 5-fold cross-validation on the training data and once on the test data
6. Saves the models to models/*.joblib and all results to models/metrics.json
   (the Streamlit app reads that file, so its numbers always match this script)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "heart.csv"
MODEL_DIR = ROOT / "models"
SEED = 42

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
# Coded categories: the numbers are labels, not amounts, so Logistic Regression one-hot encodes them
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]


def load_data():
    df = pd.read_csv(DATA_PATH)
    rows_before = len(df)
    df = df.dropna().reset_index(drop=True)
    # "num" is 0 (no disease) to 4 (severe). We predict presence: 0 = no, 1 = yes.
    df["target"] = (df["num"] > 0).astype(int)
    return df, rows_before


def build_models():
    logistic = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])

    # Pruned tree: pick depth and leaf size by cross-validation instead of letting it grow fully
    tree = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        param_grid={"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [1, 5, 10, 20]},
        scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    )

    forest = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1,
    )

    return {
        "logistic_regression": ("Logistic Regression", logistic),
        "decision_tree": ("Decision Tree (pruned)", tree),
        "random_forest": ("Random Forest", forest),
    }


def scores(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def logistic_contribution_spec(pipeline, X_train):
    """Store what the app needs to explain a Logistic Regression prediction.

    Each input's contribution = coefficient x (patient value - average training value),
    measured in log-odds. Positive pushes the estimate up, negative pulls it down.
    """
    prep = pipeline.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    coefs = pipeline.named_steps["model"].coef_[0]
    means = np.asarray(prep.transform(X_train)).mean(axis=0)
    return {"transformed_names": names, "coefficients": coefs.tolist(), "train_means": means.tolist()}


def main():
    df, rows_before = load_data()
    X, y = df[FEATURES], df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    MODEL_DIR.mkdir(exist_ok=True)
    results = {}

    for key, (label, model) in build_models().items():
        print(f"\n== {label}")

        # 1) Cross-validation on the training data: 5 different train/validate splits
        cv_raw = cross_validate(model, X_train, y_train, cv=cv, scoring=metric_names)
        cv_scores = {m: {"mean": float(np.mean(cv_raw[f"test_{m}"])),
                         "std": float(np.std(cv_raw[f"test_{m}"]))} for m in metric_names}

        # 2) Fit on all training data, then score once on the untouched test data
        model.fit(X_train, y_train)
        final = model.best_estimator_ if isinstance(model, GridSearchCV) else model
        prob = final.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        test_scores = scores(y_test, pred, prob)
        fpr, tpr, _ = roc_curve(y_test, prob)

        entry = {
            "label": label,
            "cv": cv_scores,
            "test": test_scores,
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
            "roc_curve": {"fpr": fpr.round(4).tolist(), "tpr": tpr.round(4).tolist()},
        }
        if isinstance(model, GridSearchCV):
            entry["best_params"] = model.best_params_
        if key == "random_forest":
            entry["feature_importance"] = dict(zip(FEATURES, final.feature_importances_.round(4).tolist()))
        if key == "logistic_regression":
            entry["explain"] = logistic_contribution_spec(final, X_train)

        joblib.dump(final, MODEL_DIR / f"{key}.joblib")
        results[key] = entry

        for m in metric_names:
            print(f"   {m:9s}  CV {cv_scores[m]['mean']:.3f} ± {cv_scores[m]['std']:.3f}   test {test_scores[m]:.3f}")

    # Best model = highest cross-validated ROC-AUC (more reliable than one test split)
    best = max(results, key=lambda k: results[k]["cv"]["roc_auc"]["mean"])

    # Two real example patients from the test data for the app's "Load example" buttons
    lr = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    test_prob = pd.Series(lr.predict_proba(X_test)[:, 1], index=X_test.index)
    low_idx = test_prob[y_test == 0].idxmin()
    high_idx = test_prob[y_test == 1].idxmax()
    to_dict = lambda i: {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in X_test.loc[i].items()}

    summary = {
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "dataset": {
            "rows_raw": rows_before,
            "rows_used": len(df),
            "rows_dropped_missing": rows_before - len(df),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "disease_rate": float(y.mean()),
            "ranges": {f: {"min": float(df[f].min()), "max": float(df[f].max()),
                           "median": float(df[f].median())} for f in NUMERIC},
        },
        "best_model": best,
        "models": results,
        "examples": {"lower_risk": to_dict(low_idx), "higher_risk": to_dict(high_idx)},
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest model by cross-validated ROC-AUC: {results[best]['label']}")
    print(f"Saved models and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    main()
