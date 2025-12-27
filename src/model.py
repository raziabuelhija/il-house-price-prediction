import joblib
from pathlib import Path
from typing import Any

PATH = Path("models")
MODEL_PATH = PATH / "model.pkl"
PRE_PATH = PATH / "preprocessor.pkl"

def save_mod(model: Any, preprocessor: Any):
    PATH.mkdir(parents= True, exist_ok=True)
    joblib.dump(model,MODEL_PATH)
    if preprocessor is not None:
        joblib.dump(preprocessor,PRE_PATH)

def load_mod():
    model = joblib.load(MODEL_PATH)
    preprocessor = None
    if PRE_PATH.exists():
        preprocessor = joblib.load(PRE_PATH)
    return model,preprocessor
