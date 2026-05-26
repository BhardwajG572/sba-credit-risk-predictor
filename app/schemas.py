"""
app/schemas.py
--------------
Pydantic models for FastAPI request/response validation.
Sector_Name added — model was trained on 20 sector dummies.
"""

from pydantic import BaseModel, Field
from typing import Literal

SectorType = Literal[
    "Accommodation and food services",
    "Administrative and support and waste management",
    "Agriculture, forestry, fishing and hunting",
    "Arts, entertainment, and recreation",
    "Construction",
    "Educational services",
    "Finance and insurance",
    "Health care and social assistance",
    "Information",
    "Management of companies and enterprises",
    "Manufacturing",
    "Mining, quarrying, and oil and gas extraction",
    "Other services",
    "Professional, scientific, and technical services",
    "Public administration",
    "Real estate and rental and leasing",
    "Retail trade",
    "Transportation and warehousing",
    "Unknown / Undefined",
    "Utilities",
    "Wholesale trade",
]


class LoanPredictionRequest(BaseModel):
    NoEmp           : int   = Field(..., example=10)
    CreateJob       : int   = Field(..., example=2)
    GrAppv          : float = Field(..., example=150000)
    SBA_Appv        : float = Field(..., example=120000)
    Term            : int   = Field(..., example=84)
    NewExist        : Literal["New_business", "Existing_business"] = Field(..., example="Existing_business")
    FranchiseStatus : Literal["Franchise", "No Franchise"]         = Field(..., example="No Franchise")
    Sector_Name     : SectorType                                   = Field(..., example="Retail trade")
    UrbanRural      : Literal["Urban", "Rural", "Undefined"]       = Field(..., example="Urban")
    State           : str   = Field(..., example="CA")
    RevLineCr       : Literal["Y", "N"] = Field(..., example="N")
    LowDoc          : Literal["Y", "N"] = Field(..., example="N")

    class Config:
        json_schema_extra = {
            "example": {
                "NoEmp": 10, "CreateJob": 2,
                "GrAppv": 150000, "SBA_Appv": 120000, "Term": 84,
                "NewExist": "Existing_business",
                "FranchiseStatus": "No Franchise",
                "Sector_Name": "Retail trade",
                "UrbanRural": "Urban",
                "State": "CA",
                "RevLineCr": "N",
                "LowDoc": "N",
            }
        }


class LoanPredictionResponse(BaseModel):
    prediction          : int
    default_probability : float
    risk_label          : str
    top_risk_drivers    : dict
    model_version       : str


class HealthResponse(BaseModel):
    status       : str
    model_loaded : bool
    message      : str
