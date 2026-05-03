from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

from src.config import MODEL_PATH

app = FastAPI()

model = joblib.load(MODEL_PATH)

class InputData(BaseModel):
    features: list

@app.get("/")
def home():
    return {"message": "API Running"}

@app.post("/predict")
def predict(data: InputData):
    arr = np.array(data.features).reshape(1, -1)
    pred = model.predict(arr)[0]
    prob = model.predict_proba(arr)[0][1]

    return {"churn": int(pred), "probability": float(prob)}
