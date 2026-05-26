"""
training_pipeline.py
--------------------
Single entry point for the full training pipeline.

Run this ONCE to generate all artifacts.

Usage:
    python training_pipeline.py --data_path data/SBA_cleaned_new_dev.csv

What it does (in order):
    1. Ingest  — load CSV, apply year filter
    2. Transform — feature engineering, encoding, leakage removal
    3. Split   — stratified 80/20 train/test
    4. Encode  — TargetEncoder on State (fit on train ONLY)
    5. Scale   — StandardScaler (fit on train ONLY)
    6. Train   — XGBoost with cost-sensitive learning
    7. Evaluate — metrics on test set
    8. SHAP    — summary plot saved to reports/

Output artifacts (all in artifacts/ folder):
    model.pkl
    encoder.pkl
    scaler.pkl
    feature_names.pkl

After running this:
    Start API:       uvicorn app.main:app --reload --port 8000
    Start Streamlit: streamlit run streamlit_app/app.py
"""

import argparse
import logging
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data_ingestion     import load_raw_data
from src.data_transformation import transform
from src.encoder            import fit_target_encoder, fit_scaler
from src.model_trainer      import train
from src.model_evaluation   import evaluate, generate_shap_summary
from config                 import TEST_SIZE, RANDOM_STATE, TARGET_COLUMN

# ── Logging setup ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/training.log"),
    ],
)
logger = logging.getLogger("training_pipeline")


def run(data_path: str):
    logger.info("=" * 60)
    logger.info("SBA CREDIT RISK — TRAINING PIPELINE")
    logger.info("=" * 60)

    # ── 1. Ingest ─────────────────────────────────────────────────
    logger.info("STEP 1/7: Data ingestion")
    df_raw = load_raw_data(data_path)

    # ── 2. Transform ──────────────────────────────────────────────
    logger.info("STEP 2/7: Data transformation")
    df_clean = transform(df_raw)

    # ── 3. Split ──────────────────────────────────────────────────
    logger.info("STEP 3/7: Train/test split")
    X = df_clean.drop(columns=[TARGET_COLUMN])
    y = df_clean[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y,          # Preserve class ratio in both splits
    )
    logger.info(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    logger.info(f"Train class dist: {y_train.value_counts().to_dict()}")

    # ── 4. Target encode State ────────────────────────────────────
    # IMPORTANT: fit AFTER split, on train only
    logger.info("STEP 4/7: Target encoding (State)")
    X_train_enc, X_test_enc = fit_target_encoder(X_train, y_train, X_test)

    # ── 5. Scale ──────────────────────────────────────────────────
    # IMPORTANT: fit AFTER split, on train only
    logger.info("STEP 5/7: Scaling")
    X_train_scaled, X_test_scaled, feature_names = fit_scaler(
        X_train_enc, X_test_enc
    )

    # ── 6. Train ──────────────────────────────────────────────────
    logger.info("STEP 6/7: Model training")
    model = train(X_train_scaled, y_train, X_test_scaled, y_test)

    # ── 7. Evaluate ───────────────────────────────────────────────
    logger.info("STEP 7/7: Evaluation + SHAP")
    metrics = evaluate(model, X_test_scaled, y_test, feature_names)
    generate_shap_summary(model, X_test_scaled, feature_names)

    # ── Done ──────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info(f"Recall on defaults: {metrics['recall']:.4f}")
    logger.info(f"ROC AUC:            {metrics['roc_auc']:.4f}")
    logger.info("")
    logger.info("Artifacts generated:")
    logger.info("  artifacts/model.pkl")
    logger.info("  artifacts/encoder.pkl")
    logger.info("  artifacts/scaler.pkl")
    logger.info("  artifacts/feature_names.pkl")
    logger.info("  reports/shap_summary.png")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  API:       uvicorn app.main:app --reload --port 8000")
    logger.info("  Streamlit: streamlit run streamlit_app/app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train SBA Credit Risk Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python training_pipeline.py --data_path data/SBA_cleaned_new_dev.csv
  python training_pipeline.py --data_path C:/Users/Name/Downloads/SBA_cleaned_new_dev.csv
        """
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Full path to SBA_cleaned_new_dev.csv",
    )
    args = parser.parse_args()

    # Validate path exists before starting
    if not Path(args.data_path).exists():
        print(f"\nERROR: File not found: {args.data_path}")
        print("Check the path and try again.\n")
        sys.exit(1)

    run(args.data_path)
