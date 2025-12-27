from pydantic import BaseModel, Field
from typing import Optional

class PredictRequest(BaseModel):
    city: str
    neighborhood: Optional[str] = None
    property_type: str
    rooms: float = Field(..., ge=0)
    area_sqm: float = Field(..., gt=0)
    floor: int = Field(..., ge=0)
    year_built: int = Field(..., ge=1900, le=2100)
    has_elevator: int = Field(..., ge=0, le=1)
    has_parking: int = Field(..., ge=0, le=1)

class PredictResponse(BaseModel):
    predicted_price: float
    currency: str = "ILS"
    model_version: str = "0.1.0"
