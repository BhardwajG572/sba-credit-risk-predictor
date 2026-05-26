"""
src/data_transformation.py
---------------------------
RESPONSIBILITY: All feature engineering, encoding, and column cleanup.
No model fitting. No data loading. Pure deterministic transformations.

Same input → always same output, regardless of when you run it.

Verified against SBA_cleaned_new_dev.csv:
  31 final features after all transformations
  0 null values after dropna
  State column preserved for TargetEncoder (fitted separately in encoder.py)
"""

import logging
import numpy as np
import pandas as pd
from config import (
    TARGET_MAP, TARGET_COLUMN,
    LEAKAGE_COLS, HIGH_VIF_COLS, SECTOR_BASELINE_COL,
    FRANCHISE_YES, NEW_BUSINESS, REVOLVING_YES, LOWDOC_YES,
)

logger = logging.getLogger(__name__)


# ── Feature engineering ───────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create 6 new features from existing columns.
    Must run BEFORE dropping source columns.
    """
    # How much of the loan is government-backed
    df["SBA_Guarantee_Ratio"] = df["SBA_Appv"] / df["GrAppv"]

    # Loans >= 240 months (20 years) are typically real-estate secured
    df["Is_Real_Estate_Backed"] = np.where(df["Term"] >= 240, 1, 0)

    # Business age proxy
    df["Is_Startup"]   = np.where(df["NewExist"] == NEW_BUSINESS, 1, 0)

    # Franchise flag
    df["Is_Franchise"] = np.where(df["FranchiseStatus"] == FRANCHISE_YES, 1, 0)

    # Loan structure flags
    df["Is_RevLineCr"] = np.where(df["RevLineCr"] == REVOLVING_YES, 1, 0)
    df["Is_LowDoc"]    = np.where(df["LowDoc"]    == LOWDOC_YES,    1, 0)

    logger.info("Feature engineering: 6 features created "
                "(SBA_Guarantee_Ratio, Is_Real_Estate_Backed, Is_Startup, "
                "Is_Franchise, Is_RevLineCr, Is_LowDoc)")
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map MIS_Status text labels to binary integers.
    'P I F'   → 0  (Paid In Full — no default)
    'CHGOFF'  → 1  (Charged Off  — default)
    """
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map(TARGET_MAP)

    nulls = df[TARGET_COLUMN].isnull().sum()
    if nulls > 0:
        logger.warning(
            f"{nulls} rows have unmapped MIS_Status values — dropping them."
        )
        df = df.dropna(subset=[TARGET_COLUMN])

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)
    logger.info(
        f"Target encoded. Distribution: "
        f"{df[TARGET_COLUMN].value_counts().to_dict()}"
    )
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode UrbanRural and Sector_Name.
    Drop source text columns.

    UrbanRural one-hot (drop_first=True → drops 'Rural' baseline):
        → UrbanRural_Undefined
        → UrbanRural_Urban

    Sector_Name → 21 dummies, 'Unknown / Undefined' dropped as baseline.
    """
    # UrbanRural
    df = pd.get_dummies(df, columns=["UrbanRural"], drop_first=True, dtype=int)
    logger.info(
        f"UrbanRural encoded → "
        f"{[c for c in df.columns if 'UrbanRural' in c]}"
    )

    # Sector_Name
    if "Sector_Name" in df.columns:
        sector_dummies = pd.get_dummies(df["Sector_Name"], prefix="Sector", dtype=int)
        df = pd.concat([df, sector_dummies], axis=1)
        df.drop("Sector_Name", axis=1, inplace=True)
        logger.info(
            f"Sector_Name encoded → "
            f"{sector_dummies.shape[1]} sector columns"
        )

    # Drop source text columns now replaced by engineered features
    src_to_drop = ["NewExist", "FranchiseStatus", "RevLineCr", "LowDoc"]
    df = df.drop(columns=[c for c in src_to_drop if c in df.columns])

    return df


def drop_leakage_and_vif(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove:
    1. Post-default leakage columns (not available at prediction time)
    2. High-VIF columns (confirmed multicollinearity in notebook)
    3. Sector baseline dummy (prevents dummy variable trap)
    """
    all_to_drop = LEAKAGE_COLS + HIGH_VIF_COLS + [SECTOR_BASELINE_COL]
    existing    = [c for c in all_to_drop if c in df.columns]
    df          = df.drop(columns=existing)
    logger.info(f"Dropped {len(existing)} leakage/VIF columns.")
    return df


# ── Master function ───────────────────────────────────────────────

def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run full transformation pipeline in correct order.

    Order matters:
    1. engineer_features  — needs source cols (Term, SBA_Appv, etc.)
    2. encode_target      — maps MIS_Status text → 0/1
    3. encode_categoricals— one-hot UrbanRural + Sector_Name
    4. drop_leakage_and_vif— removes source cols + leakage cols
    5. dropna             — final cleanup

    Returns clean DataFrame with:
    - MIS_Status as integer target (0/1)
    - State as string (TargetEncoder applied later, after split)
    - 31 numeric feature columns
    - 0 null values
    """
    df = df.copy()

    df = engineer_features(df)
    df = encode_target(df)
    df = encode_categoricals(df)
    df = drop_leakage_and_vif(df)

    before = len(df)
    df     = df.dropna()
    logger.info(
        f"dropna: removed {before - len(df)} rows. "
        f"Final shape: {df.shape}"
    )

    logger.info(f"Final columns ({df.shape[1]}): {df.columns.tolist()}")
    return df
