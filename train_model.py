"""
train_model.py
Trains the malaria risk model and saves the COMPLETE pipeline
(preprocessing + SVM) plus its metadata into the artifacts/ folder.

Run:  python train_model.py
"""

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("train_model")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "synthetic_malaria_risk_training_data.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_VERSION = "malaria-svm-v1"
TARGET = "malaria_risk_level"
DROP_COLUMNS = ["record_id", "observation_date", "malaria_risk_level", "high_risk_label"]
CATEGORICAL = ["area_name"]
SEED = 42


def build_pipeline(numeric_features):
    """Preprocessing + SVM in ONE object, so training and serving use the same steps."""
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),   # fill gaps with the training median
        ("scale", StandardScaler()),                    # put numbers on the same scale
    ])
    preprocessing = ColumnTransformer([
        ("num", numeric_steps, numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),  # district -> 0/1 columns
    ])
    return Pipeline([
        ("prep", preprocessing),
        ("model", SVC(random_state=SEED)),   # final model chosen in Week 1 (default settings)
    ])


def main():
    df = pd.read_csv(DATA_PATH)
    logger.info("Loaded data: %d rows, %d columns", *df.shape)

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]
    features = list(X.columns)
    numeric_features = [c for c in features if c not in CATEGORICAL]

    # Same split as Week 1: 80/20, stratified, fixed seed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipeline = build_pipeline(numeric_features)

    # Cross-validation on training data only (used to choose the model)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")

    # Fit on all training rows, then evaluate ONCE on the held-out test set
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    high_recall = recall_score(y_test, pred, labels=["High"], average=None)[0]
    high_as_low = int(((y_test == "High") & (pred == "Low")).sum())

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_DIR / "model.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "model_type": "SVC (default settings) inside a preprocessing Pipeline",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "synthetic_malaria_risk_training_data.csv (SYNTHETIC classroom data, 600 rows, 10 districts)",
        "target": TARGET,
        "classes": sorted(y.unique().tolist()),
        "feature_schema": features,
        "districts": sorted(X["area_name"].unique().tolist()),
        "split": {"method": "stratified random 80/20", "random_state": SEED,
                  "train_rows": len(X_train), "test_rows": len(X_test)},
        "validation_macro_f1_cv5": round(float(cv_f1.mean()), 3),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "test_macro_f1": round(float(f1_score(y_test, pred, average="macro")), 3),
        "test_high_recall": round(float(high_recall), 3),
        "test_high_predicted_as_low": high_as_low,
        "runtime_version": {"python": platform.python_version(),
                            "scikit_learn": sklearn.__version__,
                            "pandas": pd.__version__},
        "disclaimer": "Synthetic learning demo only. Not validated for real public-health decisions.",
    }
    with open(ARTIFACT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved artifacts/model.joblib and artifacts/metadata.json (%s)", MODEL_VERSION)
    logger.info("CV macro F1 = %.3f | Test accuracy = %.3f | Test macro F1 = %.3f | High recall = %.2f",
                metadata["validation_macro_f1_cv5"], metadata["test_accuracy"],
                metadata["test_macro_f1"], metadata["test_high_recall"])


if __name__ == "__main__":
    main()
