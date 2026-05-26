"""
src/model_trainer.py
---------------------
RESPONSIBILITY: Train XGBoost, evaluate on test set, save model.

Key design decisions:
1. scale_pos_weight computed dynamically from actual class distribution
2. eval_set passed to fit() for early stopping visibility
3. Model saved immediately after training — never lost
"""

import joblib
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, recall_score, f1_score
from config import MODEL_PATH, XGB_PARAMS, MODEL_VERSION

logger = logging.getLogger(__name__)


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Compute XGBoost's scale_pos_weight parameter.
    Formula: count(class 0) / count(class 1)

    This tells XGBoost: penalise missing a default N times more
    than missing a paid loan. Critical for imbalanced datasets.

    SBA dataset after filter:
      Paid (0):    ~715,589   (~82%)
      Default (1): ~155,665   (~18%)
      Ratio: ~4.6
    """
    paid    = int(np.sum(y_train == 0))
    default = int(np.sum(y_train == 1))
    ratio   = paid / default

    logger.info(f"Class distribution:")
    logger.info(f"  Paid (0):    {paid:,}")
    logger.info(f"  Default (1): {default:,}")
    logger.info(f"  scale_pos_weight: {ratio:.2f}")

    return ratio


def train(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
) -> xgb.XGBClassifier:
    """
    Train XGBoost classifier.
    Saves model to artifacts/model.pkl.

    Parameters
    ----------
    X_train_scaled : scaled training features (numpy array)
    y_train        : training labels (0/1)
    X_test_scaled  : scaled test features (numpy array)
    y_test         : test labels (0/1)

    Returns
    -------
    Fitted XGBClassifier
    """
    ratio  = compute_scale_pos_weight(y_train)
    params = {**XGB_PARAMS, "scale_pos_weight": ratio}

    model = xgb.XGBClassifier(**params)

    logger.info("Training XGBoost... (5-10 min on full dataset)")
    model.fit(
        X_train_scaled,
        y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False,
    )
    logger.info("Training complete.")

    # ── Quick eval ────────────────────────────────────────────────
    y_pred = model.predict(X_test_scaled)
    recall = recall_score(y_test, y_pred, pos_label=1)
    f1     = f1_score(y_test, y_pred, pos_label=1)
    logger.info(f"Recall on defaults: {recall:.4f}  |  F1: {f1:.4f}")

    # ── Save ──────────────────────────────────────────────────────
    joblib.dump(model, MODEL_PATH)
    logger.info(f"Model saved → {MODEL_PATH}")

    return model


def load_model() -> xgb.XGBClassifier:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run: python training_pipeline.py first."
        )
    return joblib.load(MODEL_PATH)
