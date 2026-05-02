# -----------------------------
# IMPORTS
# -----------------------------
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("models/house_price_model.pkl")

# -----------------------------
# CREATE APP
# -----------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# INPUT FORMAT
# -----------------------------
class House(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    floors: int
    age: int

# -----------------------------
# HOME ROUTE
# -----------------------------
@app.get("/")
def home():
    return {"message": "House Price Prediction API is running"}

# -----------------------------
# PREDICT ROUTE
# -----------------------------
@app.post("/predict")
def predict_price(house: House):
    data = pd.DataFrame([house.dict()])
    prediction = model.predict(data)[0]

    return {
        "predicted_price": round(prediction, 2)
    }