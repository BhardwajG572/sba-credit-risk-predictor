"""
src/model_evaluation.py
------------------------
RESPONSIBILITY: Two jobs:
1. Batch evaluation after training — metrics + SHAP summary plot
2. Per-prediction SHAP — used by both FastAPI and Streamlit

Separated from trainer so training stays focused on one thing.
"""

import logging
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")  # Non-interactive — safe for servers and Docker
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
    roc_auc_score,
)
from config import REPORTS_DIR, SHAP_SAMPLE_SIZE, SHAP_TOP_N

logger = logging.getLogger(__name__)


def evaluate(
    model,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    feature_names: list,
) -> dict:
    """
    Compute full evaluation metrics on test set.

    Primary metric: Recall on class 1 (defaults).
    We care most about catching high-risk loans, not accuracy.

    Returns dict of metrics — used in training pipeline logs
    and displayed in Streamlit dashboard.
    """
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy"  : round(float(accuracy_score(y_test, y_pred)), 4),
        "recall"    : round(float(recall_score(y_test, y_pred, pos_label=1)), 4),
        "precision" : round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1"        : round(float(f1_score(y_test, y_pred, pos_label=1)), 4),
        "roc_auc"   : round(float(roc_auc_score(y_test, y_prob)), 4),
    }

    logger.info("=" * 50)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 50)
    for k, v in metrics.items():
        logger.info(f"  {k:12s}: {v:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Paid','Default'])}")

    return metrics


def generate_shap_summary(
    model,
    X_test_scaled: np.ndarray,
    feature_names: list,
) -> str:
    """
    Generate SHAP beeswarm summary plot and save to reports/.
    Uses sample of SHAP_SAMPLE_SIZE rows for speed.

    Returns path to saved PNG.
    """
    REPORTS_DIR.mkdir(exist_ok=True)
    out_path = str(REPORTS_DIR / "shap_summary.png")

    logger.info(f"Generating SHAP summary on {SHAP_SAMPLE_SIZE} samples...")

    sample = pd.DataFrame(
        X_test_scaled[:SHAP_SAMPLE_SIZE],
        columns=feature_names
    )

    # TreeExplainer — exact and fast for tree-based models
    explainer  = shap.TreeExplainer(model)
    shap_vals  = explainer.shap_values(sample)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, sample, show=False)
    plt.title("SHAP Summary: Drivers of SBA Loan Default", fontsize=13, pad=15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"SHAP summary saved → {out_path}")
    return out_path


def get_shap_for_instance(
    model,
    instance_scaled: np.ndarray,
    feature_names: list,
) -> dict:
    """
    SHAP values for a single prediction instance.
    Called by prediction_pipeline.py for every API/Streamlit request.

    Returns top SHAP_TOP_N features sorted by absolute impact.
    Positive = pushes toward default.
    Negative = pushes toward paid.
    """
    explainer  = shap.TreeExplainer(model)
    instance_df = pd.DataFrame([instance_scaled], columns=feature_names)
    shap_vals   = explainer.shap_values(instance_df)[0]

    explanation = {
        name: round(float(val), 4)
        for name, val in zip(feature_names, shap_vals)
    }

    # Sort by absolute impact descending, keep top N
    explanation = dict(
        sorted(explanation.items(), key=lambda x: abs(x[1]), reverse=True)[:SHAP_TOP_N]
    )

    return explanation
