from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app=FastAPI()

model=joblib.load("health_model.pkl")

knnmodel=joblib.load("fit_knn.pkl")

class HealthData(BaseModel):

    Age:int
    Gender:int
    Height_cm:float
    Weight_kg:float
    BMI:float
    Activity_Level:int
    Daily_Calorie_Requirement:int
    Daily_Calorie_Consumed:int
    Protein_Intake_g:float
    Carbohydrate_Intake_g:float
    Fat_Intake_g:float
    Water_Intake_Liters:float
    Diet_Type:int


@app.get("/")
def home():
    return {"message": "Health Prediction API is running"}

@app.post("/predict")
def predict(data: HealthData):

    values = [[
        data.Age,
        data.Gender,
        data.Height_cm,
        data.Weight_kg,
        data.BMI,
        data.Activity_Level,
        data.Daily_Calorie_Requirement,
        data.Daily_Calorie_Consumed,
        data.Protein_Intake_g,
        data.Carbohydrate_Intake_g,
        data.Fat_Intake_g,
        data.Water_Intake_Liters,
        data.Diet_Type
    ]]

    prediction = model.predict(values)

    if prediction[0]==0:
        mes="fat"
    elif prediction[0]==1:
        mes="healthy"
    return {
        "prediction": mes
    }

class KNNdata(BaseModel):

    age:int
    hours:int
   
@app.get("/fit")
def home():
    return {
        "message":"knn model is running"
    }

@app.post("/knnpredict")
def predict(data:KNNdata):
    values1=[
        [data.age,
         data.hours]
    ]

    knnprediction=knnmodel.predict(values1)

    return {
        "message":knnprediction
    }