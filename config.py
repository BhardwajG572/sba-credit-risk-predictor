"""
config.py
---------
Single source of truth for all project constants.
Every module imports from here — no hardcoded strings anywhere else.

If you need to change a column name, path, or constant:
change it HERE once, and it propagates everywhere automatically.
"""

from pathlib import Path

# ── Project root (wherever this file lives) ───────────────────────
ROOT_DIR = Path(__file__).parent

# ── Directory paths ───────────────────────────────────────────────
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR   = ROOT_DIR / "reports"
LOGS_DIR      = ROOT_DIR / "logs"
DATA_DIR      = ROOT_DIR / "data"

# Create them if they don't exist
for d in [ARTIFACTS_DIR, REPORTS_DIR, LOGS_DIR, DATA_DIR]:
    d.mkdir(exist_ok=True)

# ── Artifact filenames ────────────────────────────────────────────
MODEL_PATH         = ARTIFACTS_DIR / "model.pkl"
SCALER_PATH        = ARTIFACTS_DIR / "scaler.pkl"
ENCODER_PATH       = ARTIFACTS_DIR / "encoder.pkl"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names.pkl"

# ── Data loading ──────────────────────────────────────────────────
# Filter loans approved before 2010 to avoid lookahead leakage
APPROVAL_FY_CUTOFF = 2010
TARGET_COLUMN      = "MIS_Status"

# ── Target variable mapping ───────────────────────────────────────
# Verified against SBA_cleaned_new_dev.csv
TARGET_MAP = {"P I F": 0, "CHGOFF": 1}   # 0 = paid, 1 = default

# ── Columns to drop (leakage sources) ────────────────────────────
# Post-default information — not available at decision time
LEAKAGE_COLS = [
    "LoanNr_ChkDgt", "Name", "City", "Zip",
    "Bank", "BankState", "NAICS",
    "ApprovalDate", "DisbursementDate",
    "DisbursementGross", "BalanceGross",
    "ChgOffPrinGr", "ChgOffDate",
    "Sector", "FranchiseCode", "ApprovalFY",
]

# High multicollinearity — confirmed by VIF analysis in notebook
HIGH_VIF_COLS = ["Term", "GrAppv", "SBA_Appv", "RetainedJob"]

# Sector dummy baseline — drop to prevent dummy variable trap
SECTOR_BASELINE_COL = "Sector_Unknown / Undefined"

# ── Categorical column exact string values ────────────────────────
# Verified from CSV — must match exactly for encoding to work
FRANCHISE_YES   = "Franchise"       # FranchiseStatus
FRANCHISE_NO    = "No Franchise"
NEW_BUSINESS    = "New_business"    # NewExist
EXISTING_BIZ    = "Existing_business"
REVOLVING_YES   = "Y"               # RevLineCr
LOWDOC_YES      = "Y"               # LowDoc
URBAN           = "Urban"           # UrbanRural
RURAL           = "Rural"
UNDEFINED_LOC   = "Undefined"

# ── Model hyperparameters ─────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators"  : 100,
    "learning_rate" : 0.1,
    "max_depth"     : 6,
    "random_state"  : 42,
    "eval_metric"   : "logloss",
    "n_jobs"        : -1,
    "verbosity"     : 0,
    # scale_pos_weight computed dynamically from data
}

# ── Train/test split ──────────────────────────────────────────────
TEST_SIZE    = 0.20
RANDOM_STATE = 42

# ── SHAP ──────────────────────────────────────────────────────────
SHAP_SAMPLE_SIZE = 5000   # rows to use for batch SHAP summary plot
SHAP_TOP_N       = 5      # top drivers returned per prediction

# ── Risk thresholds ───────────────────────────────────────────────
HIGH_RISK_THRESHOLD   = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

# ── API ───────────────────────────────────────────────────────────
API_HOST    = "0.0.0.0"
API_PORT    = 8000
API_VERSION = "1.0.0"
MODEL_VERSION = "xgboost-v1.0"
