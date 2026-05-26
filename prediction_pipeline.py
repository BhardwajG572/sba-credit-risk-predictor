import logging
import numpy as np
import pandas as pd
from config import (
    HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD,
    MODEL_VERSION, SHAP_TOP_N,
    FRANCHISE_YES, NEW_BUSINESS, REVOLVING_YES, LOWDOC_YES,
    URBAN, UNDEFINED_LOC,
)
from src.encoder       import load_encoder, load_scaler, load_feature_names
from src.model_trainer import load_model
from src.model_evaluation import get_shap_for_instance

logger = logging.getLogger(__name__)
_predictor = None


class CreditRiskPredictor:

    def __init__(self):
        logger.info("Loading artifacts...")
        self.model         = load_model()
        self.encoder       = load_encoder()
        self.scaler        = load_scaler()
        self.feature_names = load_feature_names()
        logger.info(f"Ready. {len(self.feature_names)} features loaded.")

    def _encode_state(self, state: str) -> float:
        """
        Encode state string to learned default rate.
        Bypasses encoder.transform() to avoid dimension mismatch.

        Encoder internals (verified):
          ordinal_encoder.mapping[0]['mapping'] -> state -> ordinal int
          mapping['State']                      -> ordinal int -> rate
          _mean                                 -> global fallback
        """
        try:
            oe_map = self.encoder.ordinal_encoder.mapping[0]['mapping']
            target = self.encoder.mapping['State']
            mean   = float(self.encoder._mean)
            if state not in oe_map.index:
                return mean
            ordinal = int(oe_map[state])
            if ordinal not in target.index:
                return mean
            return float(target[ordinal])
        except Exception:
            return float(getattr(self.encoder, '_mean', 0.1869))

    def _build_features(self, data: dict) -> pd.DataFrame:
        """
        Build complete feature row including Sector dummy.

        Sector_Name maps to "Sector_{sector_name}" column.
        "Unknown / Undefined" is the training baseline (all zeros) - correct.
        All other missing sector dummies filled by _align_columns().
        """
        row = {
            "NoEmp"                : data["NoEmp"],
            "CreateJob"            : data["CreateJob"],
            "State"                : self._encode_state(data["State"]),
            "SBA_Guarantee_Ratio"  : data["SBA_Appv"] / data["GrAppv"],
            "Is_Real_Estate_Backed": 1 if data["Term"] >= 240 else 0,
            "Is_Startup"           : 1 if data["NewExist"] == NEW_BUSINESS else 0,
            "Is_Franchise"         : 1 if data["FranchiseStatus"] == FRANCHISE_YES else 0,
            "Is_RevLineCr"         : 1 if data["RevLineCr"] == REVOLVING_YES else 0,
            "Is_LowDoc"            : 1 if data["LowDoc"] == LOWDOC_YES else 0,
            "UrbanRural_Undefined" : 1 if data["UrbanRural"] == UNDEFINED_LOC else 0,
            "UrbanRural_Urban"     : 1 if data["UrbanRural"] == URBAN else 0,
        }

        # Setting correct Sector dummy to 1
        # "Unknown / Undefined" is the dropped baseline -> stays all zeros
        sector_name = data.get("Sector_Name", "Unknown / Undefined")
        sector_col  = f"Sector_{sector_name}"
        if sector_col in self.feature_names:
            row[sector_col] = 1

        return pd.DataFrame([row])

    def _align_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align to exact training columns and order. Fill missing with 0."""
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_names]

    def predict(self, input_data: dict) -> dict:
        df_raw      = self._build_features(input_data)
        df_aligned  = self._align_columns(df_raw)
        instance_sc = self.scaler.transform(df_aligned)[0]

        prediction = int(self.model.predict([instance_sc])[0])
        proba      = float(self.model.predict_proba([instance_sc])[0][1])

        if proba >= HIGH_RISK_THRESHOLD:
            risk_label = "High Risk"
        elif proba >= MEDIUM_RISK_THRESHOLD:
            risk_label = "Medium Risk"
        else:
            risk_label = "Low Risk"

        top_drivers = get_shap_for_instance(
            self.model, instance_sc, self.feature_names
        )

        return {
            "prediction"          : prediction,
            "default_probability" : round(proba, 4),
            "risk_label"          : risk_label,
            "top_risk_drivers"    : top_drivers,
            "model_version"       : MODEL_VERSION,
        }


def get_predictor() -> CreditRiskPredictor:
    global _predictor
    if _predictor is None:
        _predictor = CreditRiskPredictor()
    return _predictor
