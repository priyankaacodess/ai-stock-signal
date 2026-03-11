from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

try:
    from xgboost import XGBClassifier

    _XGBOOST_IMPORT_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001
    XGBClassifier = None  # type: ignore[assignment]
    _XGBOOST_IMPORT_ERROR = str(exc)


@dataclass
class TrainResult:
    model: object
    model_name: str
    model_warning: str | None
    split_index: int
    accuracy: float
    roc_auc: float | None
    test_predicted_up_rate: float


def train_model(df: pd.DataFrame, feature_columns: list[str]) -> TrainResult:
    if len(df) < 120:
        raise ValueError("At least 120 rows are required to train a useful model.")

    split_index = int(len(df) * 0.8)
    split_index = max(split_index, 1)
    split_index = min(split_index, len(df) - 1)

    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    x_train = train_df[feature_columns]
    y_train = train_df["target_up"]
    x_test = test_df[feature_columns]
    y_test = test_df["target_up"]

    if XGBClassifier is not None:
        model = XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        model_name = "XGBoost"
        model_warning = None
    else:
        model = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=350,
            random_state=42,
        )
        model_name = "HistGradientBoosting (fallback)"
        model_warning = (
            "XGBoost could not be imported in this environment. "
            f"Fallback model is active. Import error: {_XGBOOST_IMPORT_ERROR}"
        )

    model.fit(x_train, y_train)

    test_proba = model.predict_proba(x_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)

    accuracy = float(accuracy_score(y_test, test_pred))
    predicted_up_rate = float(np.mean(test_pred))

    roc_auc: float | None
    if y_test.nunique() < 2:
        roc_auc = None
    else:
        roc_auc = float(roc_auc_score(y_test, test_proba))

    return TrainResult(
        model=model,
        model_name=model_name,
        model_warning=model_warning,
        split_index=split_index,
        accuracy=accuracy,
        roc_auc=roc_auc,
        test_predicted_up_rate=predicted_up_rate,
    )


def predict_probability_up(model: object, latest_row: pd.DataFrame) -> float:
    return float(model.predict_proba(latest_row)[:, 1][0])
