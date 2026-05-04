""" uvicorn app.app:app --reload """
from fastapi import FastAPI
import joblib
import pandas as pd 
from pydantic import BaseModel
import numpy as np

from fastapi.middleware.cors import CORSMiddleware


# Create a FastAPI application instance
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the pre-trained machine learning model
model = joblib.load("diabetes_pipeline.joblib")

class Data(BaseModel):
    pregnant:int
    glucose :int
    bp :int
    skin :int      
    insulin :int      
    bmi  :float      
    pedigree:float
    age:int 

FEATURE_COLUMNS = [
    "pregnant",
    "glucose",
    "bp",
    "skin",
    "insulin",
    "bmi",
    "pedigree",
    "age"
]   

@app.post("/predict")
def predict(data: Data):

    features = pd.DataFrame([[
        data.pregnant,
        data.glucose,
        data.bp,
        data.skin,
        data.insulin,
        data.bmi,
        data.pedigree,
        data.age
    ]], columns=FEATURE_COLUMNS)

    prediction = model.predict(features)[0]

    return {"prediction": float(prediction)}    

