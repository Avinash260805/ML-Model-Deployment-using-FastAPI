from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("features.pkl", "rb") as f:
    feature_names = pickle.load(f)

app = FastAPI(title="ML System Design API")

class PredictionInput(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    campaign: int
    previous: int
    poutcome: str

@app.get("/")
def health_check():
    return {"status": "Service is live"}

@app.post("/predict")
def predict(input_data: PredictionInput):
    input_dict = input_data.dict()
    df = pd.DataFrame([input_dict])

    df_encoded = pd.get_dummies(df)

    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)

    scaled_data = scaler.transform(df_encoded)

    prediction = model.predict(scaled_data)

    return {"prediction": int(prediction[0])}
