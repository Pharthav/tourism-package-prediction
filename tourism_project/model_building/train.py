"""Tune an XGBoost model with GridSearchCV, log the runs to MLflow and save the best model.

Run from the repo root after prep.py: python tourism_project/model_building/train.py
Reads the 4 split files from the current folder and saves tourism_project/deployment/best_model.joblib.
"""
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_PATH = Path(__file__).resolve().parents[1] / "deployment" / "best_model.joblib"

# GitHub Actions runs an MLflow server on port 5000. Locally or in Colab, set MLFLOW_TRACKING_URI=file:./mlruns
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("tourism-package-prediction")

# in GitHub Actions these files come from the data-splits artifact
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")
ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
ytest = pd.read_csv("ytest.csv").squeeze("columns")
print(f"Train {Xtrain.shape}, Test {Xtest.shape}")

# text columns are categorical, the rest are numeric
cat_cols = Xtrain.select_dtypes(include="object").columns.tolist()
num_cols = Xtrain.select_dtypes(exclude="object").columns.tolist()

# preprocessing is part of the pipeline so the app can pass raw values
# imputers fill missing values if a future file has any
# handle_unknown="ignore" so an unseen category (like the rare "Free Lancer") won't break predict
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat_cols),
)
model = make_pipeline(preprocessor, xgb.XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=1))

# ratio of non-buyers to buyers, used for scale_pos_weight
imbalance_ratio = round(float((ytrain == 0).sum() / (ytrain == 1).sum()), 2)
print(f"Class imbalance ratio (0s per 1): {imbalance_ratio}")

# small grid (32 combinations) so the GitHub Actions run stays quick
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__subsample": [0.8, 1.0],
    "xgbclassifier__scale_pos_weight": [1, imbalance_ratio],
}

# F1 because the classes are imbalanced (only ~19% buyers)
search = GridSearchCV(
    model, param_grid, scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), n_jobs=-1,
)


def short(params):
    # remove the 'xgbclassifier__' prefix from param names
    return {k.split("__", 1)[1]: v for k, v in params.items()}


def evaluate(fitted, X, y):
    pred = fitted.predict(X)
    proba = fitted.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


with mlflow.start_run(run_name="xgb-gridsearch"):
    search.fit(Xtrain, ytrain)

    # one nested run per combination with its params and CV score
    results = search.cv_results_
    for i, params in enumerate(results["params"]):
        with mlflow.start_run(run_name=f"combo-{i:02d}", nested=True):
            mlflow.log_params(short(params))
            mlflow.log_metric("cv_f1_mean", results["mean_test_score"][i])
            mlflow.log_metric("cv_f1_std", results["std_test_score"][i])

    best = search.best_estimator_
    train_metrics = evaluate(best, Xtrain, ytrain)
    test_metrics = evaluate(best, Xtest, ytest)

    # best params and train/test metrics go on the parent run
    mlflow.log_params(short(search.best_params_))
    mlflow.log_metric("best_cv_f1", search.best_score_)
    mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    mlflow.log_artifact(str(MODEL_PATH))

print(f"\nCombinations tried: {len(results['params'])}")
print(f"Best params: {short(search.best_params_)}")
print(f"Best cross-validated F1: {search.best_score_:.4f}")
print("\nMetrics (threshold 0.5):")
print(pd.DataFrame({"train": train_metrics, "test": test_metrics}).round(4).to_string())
print("\nClassification report (test set):")
print(classification_report(ytest, best.predict(Xtest), digits=4))
print(f"Saved model to {MODEL_PATH}")
