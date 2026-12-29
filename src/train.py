"""Train and evaluate the wastage model with a time-based split."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from xgboost import XGBRegressor

from data_loader import FEATURES, TARGET, engineer_features, load_data

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "food_wastage_data.xlsx"
MODEL_DIR = ROOT / "models"
SPLIT_DATE = "2026-02-01"


def evaluate(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main():
    df = engineer_features(load_data(DATA_PATH))

    train = df[df["Date"] < SPLIT_DATE]
    test = df[df["Date"] >= SPLIT_DATE]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")

    # Baseline: always predict the training average. Any model must beat this.
    baseline = np.full(len(y_test), y_train.mean())
    base = evaluate(y_test, baseline)

    model = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.05,
                         random_state=42)
    model.fit(X_train, y_train)
    res = evaluate(y_test, model.predict(X_test))

    cv = cross_val_score(model, df[FEATURES], df[TARGET],
                         cv=TimeSeriesSplit(n_splits=5), scoring="r2")

    print(f"Baseline  MAE={base['mae']:.2f}%  R2={base['r2']:.3f}")
    print(f"XGBoost   MAE={res['mae']:.2f}%  R2={res['r2']:.3f}")
    print("CV R2 per fold:", cv.round(3), "| mean:", round(cv.mean(), 3))

    # Final model uses all data for the deployed dashboard.
    final = XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.05,
                         random_state=42).fit(df[FEATURES], df[TARGET])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_DIR / "wastage_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(
        {"baseline": base, "model": res, "cv_mean_r2": float(cv.mean())}, indent=2))
    print("Saved model to", MODEL_DIR)


if __name__ == "__main__":
    main()