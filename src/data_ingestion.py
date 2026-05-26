"""
src/data_ingestion.py
---------------------
RESPONSIBILITY: Load raw CSV from disk and apply the year filter.
Nothing else. No feature engineering. No encoding.

Why separate from transformation?
If your data source changes (CSV → database → API),
you only change this file. The rest of the pipeline is untouched.
"""

import logging
import pandas as pd
from config import APPROVAL_FY_CUTOFF, LEAKAGE_COLS

logger = logging.getLogger(__name__)


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the SBA cleaned CSV.

    Verified schema (SBA_cleaned_new_dev.csv):
    - 892,268 rows, 30 columns
    - MIS_Status: 'P I F' (paid) or 'CHGOFF' (default)
    - ApprovalFY: 1969 to 2014

    Parameters
    ----------
    filepath : str  path to SBA_cleaned_new_dev.csv

    Returns
    -------
    pd.DataFrame — raw data, year-filtered
    """
    logger.info(f"Loading data from: {filepath}")

    df = pd.read_csv(filepath)
    logger.info(f"Raw shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Apply year filter ─────────────────────────────────────────
    # Remove rows from 2011-2014 — insufficient time to observe default
    # This prevents lookahead leakage in the target variable
    before = len(df)
    df = df.dropna(subset=["ApprovalFY"]).copy()
    df["ApprovalFY"] = df["ApprovalFY"].astype(int)
    df = df[df["ApprovalFY"] <= APPROVAL_FY_CUTOFF].copy()

    logger.info(
        f"After ApprovalFY <= {APPROVAL_FY_CUTOFF} filter: "
        f"{len(df):,} rows (removed {before - len(df):,})"
    )

    # ── Basic validation ──────────────────────────────────────────
    assert "MIS_Status" in df.columns, "MIS_Status column missing from CSV"
    assert "State" in df.columns, "State column missing from CSV"

    mis_vals = set(df["MIS_Status"].dropna().unique())
    expected = {"P I F", "CHGOFF"}
    assert mis_vals <= expected, (
        f"Unexpected MIS_Status values: {mis_vals - expected}. "
        f"Expected only: {expected}"
    )

    logger.info(
        f"MIS_Status distribution: "
        f"{df['MIS_Status'].value_counts().to_dict()}"
    )

    return df
