from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI(title="Student Risk Prediction API")

# Load the saved model[cite: 1]
model = joblib.load("models/student_perf_model.joblib")

# Define the data schema for the request[cite: 1]
class StudentData(BaseModel):
    prior_gpa: float
    attendance_pct: float
    quiz_avg: float
    assign_avg: float
    midterm: float
    study_hours_wk: float
    commute_min: float
    gender: str
    school_type: str
    parent_edu: str

@app.get("/")
def home():
    return {"message": "Student Performance Prediction API is Online"}

@app.post("/predict")
def predict(data: StudentData):
    # Convert input JSON to DataFrame[cite: 1]
    input_df = pd.DataFrame([data.dict()])
    
    # Get probability and prediction[cite: 1]
    probability = model.predict_proba(input_df)[0, 1]
    prediction = int(probability >= 0.5)
    
    return {
        "at_risk_probability": round(float(probability), 4),
        "prediction": "At Risk" if prediction == 1 else "On Track"
    }
