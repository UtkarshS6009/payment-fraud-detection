
import joblib
import numpy as np

def load_model():
    return joblib.load("model/fraud_model.pkl")

def predict_transaction(model, input_array):
    input_array = input_array.reshape(1, -1)
    return model.predict(input_array)[0]
