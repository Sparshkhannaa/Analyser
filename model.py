import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier


HORIZON = 5  # must match features.HORIZON: labels look this many rows ahead

_XGB_PARAMS = dict(
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.7,
    min_child_weight=10,
    reg_lambda=5.0,
    gamma=0.1,
    random_state=42,
    verbosity=0,
)


def _pos_weight(y: pd.Series) -> float:
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return float(neg / pos) if pos > 0 else 1.0


def train_xgb(X: pd.DataFrame, y: pd.Series, purge: int = HORIZON) -> XGBClassifier:
    """Fit with early stopping on the most recent 20% of rows.

    ``purge`` rows are dropped between train and validation because each label
    looks ``HORIZON`` days ahead and would otherwise overlap the validation window.
    """
    split = int(len(X) * 0.8)
    tr_end = max(split - purge, 1)
    X_tr, X_val = X.iloc[:tr_end], X.iloc[split:]
    y_tr, y_val = y.iloc[:tr_end], y.iloc[split:]

    model = XGBClassifier(
        n_estimators=500,
        scale_pos_weight=_pos_weight(y_tr),
        eval_metric="auc",
        early_stopping_rounds=50,
        **_XGB_PARAMS,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_final_model(X: pd.DataFrame, y: pd.Series, purge: int = HORIZON) -> XGBClassifier:
    """Train the production model on *all* available history.

    Early stopping picks the tree count on a held-out slice, then the model is
    refit on every row so the most recent market behaviour is included.
    """
    probe = train_xgb(X, y, purge=purge)
    best = getattr(probe, "best_iteration", None)
    n_estimators = max(int(best) + 1, 20) if best is not None else 200
    # Scale up slightly for the larger training set.
    n_estimators = int(n_estimators * 1.25)
    model = XGBClassifier(
        n_estimators=n_estimators,
        scale_pos_weight=_pos_weight(y),
        eval_metric="auc",
        **_XGB_PARAMS,
    )
    model.fit(X, y, verbose=False)
    return model


def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    min_train_days: int = 504,
    step_days: int = 63,
    threshold: float = 0.55,
    purge: int = HORIZON,
) -> tuple[pd.DataFrame, XGBClassifier]:
    """Expanding-window out-of-sample predictions.

    The last ``purge`` rows before each test block are excluded from training:
    their labels depend on prices inside the test block (look-ahead leakage).
    """
    n = len(X)
    if n <= min_train_days:
        raise ValueError(
            f"Not enough data: {n} feature rows but min_train_days={min_train_days}. "
            "Fetch more history (e.g. --period 1825) or reduce min_train_days."
        )

    records = []
    model = None
    start = min_train_days

    while start < n:
        end = min(start + step_days, n)
        train_end = max(start - purge, 1)

        model = train_xgb(X.iloc[:train_end], y.iloc[:train_end], purge=purge)
        probs = model.predict_proba(X.iloc[start:end])[:, 1]

        for i, (idx, prob) in enumerate(zip(X.index[start:end], probs)):
            records.append(
                {
                    "date": idx,
                    "actual": int(y.iloc[start + i]),
                    "prob": float(prob),
                    "signal": int(prob >= threshold),
                }
            )
        start = end

    signals = pd.DataFrame(records).set_index("date")
    return signals, model


MODEL_DIR = "models"


def save_model(model: XGBClassifier, ticker: str) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, f"{MODEL_DIR}/{ticker}_xgb.pkl")
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": list(getattr(model, "feature_names_in_", [])),
    }
    with open(f"{MODEL_DIR}/{ticker}_meta.json", "w") as f:
        json.dump(meta, f)


def load_model(ticker: str) -> XGBClassifier:
    return joblib.load(f"{MODEL_DIR}/{ticker}_xgb.pkl")


def model_is_stale(
    ticker: str, max_age_days: int = 7, features: "list[str] | None" = None
) -> bool:
    """True if the cached model is missing, too old, or built on different features."""
    pkl_path = f"{MODEL_DIR}/{ticker}_xgb.pkl"
    meta_path = f"{MODEL_DIR}/{ticker}_meta.json"
    if not os.path.exists(pkl_path) or not os.path.exists(meta_path):
        return True
    with open(meta_path) as f:
        meta = json.load(f)
    if features is not None and meta.get("features") != list(features):
        return True
    trained_at = datetime.fromisoformat(meta["trained_at"])
    if trained_at.tzinfo is None:
        trained_at = trained_at.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - trained_at
    return age.days > max_age_days
