
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from app.model import load_model, predict_transaction

app = FastAPI()
model = load_model()

class Transaction(BaseModel):
    features: list[float]

@app.post("/predict")
def predict(data: Transaction):
    prediction = predict_transaction(model, np.array(data.features))
    return {"prediction": int(prediction)}
