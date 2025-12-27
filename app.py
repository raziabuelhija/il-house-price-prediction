from fastapi import FastAPI,HTTPException

from src.model import load_mod
from src.schemas import PredictRequest, PredictResponse
from src.preprocessing import build_features_frame

app = FastAPI(title="IL House Price Prediction API",
              description="Predict house prices in Israel based on basic property features.")

_model = None
_preprocessor = None

def get_artifacts():

    global _model, _preprocessor
    if _model is None or _preprocessor is None:
        try:
            model,pre = load_mod()
        except Exception as e:
            raise HTTPException(status_code=500,
                                detail=f"failed to load the artifact: {e}")

        if pre is None:
            raise HTTPException(
                status_code=500,
                detail="Preprocessor artifact not found.")
        
        _model = model
        _preprocessor = pre

    return _model,_preprocessor

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict",response_model=PredictResponse)
def predict(req : PredictRequest):

    model,pre = load_mod()
    payload = req.model_dump()
    features_df = build_features_frame(payload)

    try:

        X_prd = pre.transform(features_df)
        pred = model.predict(X_prd)[0]

    except Exception as e:
        raise HTTPException(status_code=500,
                                detail=f"failed to predict {e}")
    
    final_pred = PredictResponse(
        predicted_price = float(pred),
        currency = "ILS",
        model_version = "0.1.0"
    )

    return final_pred
