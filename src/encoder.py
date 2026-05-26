"""
src/encoder.py
--------------
RESPONSIBILITY: Fit encoders and scaler on TRAINING data only.
Save fitted objects to artifacts/. Load them at inference time.

WHY THIS FILE EXISTS:
TargetEncoder and StandardScaler both "learn" from data.
They must be fitted on training data ONLY — fitting on all data
would let test-set information influence the encoding (data leakage).

The fitted objects are saved as pkl files so inference can apply
exactly the same transformation that was used during training.
"""

import joblib
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import category_encoders as ce
from config import ENCODER_PATH, SCALER_PATH, FEATURE_NAMES_PATH

logger = logging.getLogger(__name__)


# ── Training-time functions (called once) ─────────────────────────

def fit_target_encoder(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> tuple:
    """
    Fit TargetEncoder on training data only.
    Transform both train and test splits.
    Save fitted encoder to artifacts/encoder.pkl.

    TargetEncoder replaces each state code with the mean default rate
    of loans from that state IN THE TRAINING SET ONLY.
    Example: 'CA' → 0.142 (14.2% of CA loans in training defaulted)

    The test set uses training-learned rates — no leakage.

    Returns: X_train_encoded, X_test_encoded (both pd.DataFrame)
    """
    encoder = ce.TargetEncoder(cols=["State"])

    # fit_transform on train — learns state default rates
    X_train_enc = encoder.fit_transform(X_train, y_train)

    # transform on test — applies training rates, NEVER refits
    X_test_enc = encoder.transform(X_test)

    joblib.dump(encoder, ENCODER_PATH)
    logger.info(f"TargetEncoder saved → {ENCODER_PATH}")
    logger.info(
        f"State encoding range: "
        f"{X_train_enc['State'].min():.4f} to {X_train_enc['State'].max():.4f}"
    )

    return X_train_enc, X_test_enc


def fit_scaler(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple:
    """
    Fit StandardScaler on training data only.
    Transform both splits.
    Save fitted scaler + feature names to artifacts/.

    StandardScaler subtracts the column mean and divides by std.
    Must be fitted on training only — test mean/std must NOT influence scaling.

    Returns: X_train_scaled (np.array), X_test_scaled (np.array), feature_names (list)
    """
    feature_names = X_train.columns.tolist()
    scaler        = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    joblib.dump(scaler,        SCALER_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)

    logger.info(f"StandardScaler saved → {SCALER_PATH}")
    logger.info(f"Feature names saved  → {FEATURE_NAMES_PATH}")
    logger.info(f"Total features: {len(feature_names)}")

    return X_train_scaled, X_test_scaled, feature_names


# ── Inference-time functions (called per prediction) ──────────────

def load_encoder() -> ce.TargetEncoder:
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"Encoder not found at {ENCODER_PATH}. "
            "Run: python training_pipeline.py first."
        )
    return joblib.load(ENCODER_PATH)


def load_scaler() -> StandardScaler:
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found at {SCALER_PATH}. "
            "Run: python training_pipeline.py first."
        )
    return joblib.load(SCALER_PATH)


def load_feature_names() -> list:
    if not FEATURE_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Feature names not found at {FEATURE_NAMES_PATH}. "
            "Run: python training_pipeline.py first."
        )
    return joblib.load(FEATURE_NAMES_PATH)
