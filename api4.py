from fastapi import FastAPI
from joblib import load
import numpy as np


app=FastAPI()

model=load(r"C:\Users\ABC\Desktop\ml\api4.joblib")


# testing purpose
@app.get("/")
def testing():
    return {"myapi:":"myapi server is working"}


# data predict
@app.get("/predict")
def predict(advertising_budget: float):

    input_data=np.array([[advertising_budget]])
    predict = model.predict(input_data)

    return{"advertising_budget":advertising_budget,"sales":predict[0]}
