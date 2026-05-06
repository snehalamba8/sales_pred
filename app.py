
# pip install fastapi uvicorn
# python -m pip install numpy
# python -m pip install joblib
# python -m uvicorn app:app --reload

from fastapi import FastAPI
from joblib import load
import numpy as np

app = FastAPI()

model = load("api4.joblib")

@app.get("/")
def testing():
    return {"myapi": "server is working"}

@app.get("/predict")
def predict(advertising_budget: float):
    input_data = np.array([[advertising_budget]])
    prediction = model.predict(input_data)
    return {"advertising_budget": advertising_budget, "sales": prediction[0]}
