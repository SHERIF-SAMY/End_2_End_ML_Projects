# 1. Library imports
import uvicorn
from fastapi import FastAPI
from cancer_patients import Cancer_Patients
import numpy as np
import pickle
import pandas as pd
# 2. Create the app object
app = FastAPI()
pickle_in = open("model.pkl","rb")
classifier=pickle.load(pickle_in)

# 3. Index route, opens automatically on http://127.0.0.1:8000
@app.get('/')
def index():
    return {'message': 'Hello, World'}

# 4. Route with a single parameter, returns the parameter within a message
#    Located at: http://127.0.0.1:8000/AnyNameHere
@app.get('/{name}')
def get_name(name: str):
    return {'Welcome ': f'{name}'}

# 3. Expose the prediction functionality, make a prediction from the passed
#    JSON data and return the predicted Bank Note with the confidence
@app.post('/predict')
def predict_cancer(data: Cancer_Patients):
    data = data.dict()
    data = {k.strip(): v for k, v in data.items()}  # Clean up keys

    Age = data['Age']
    Gender = data['Gender']
    Country_Region = data['Country_Region']
    Year = data['Year']
    Genetic_Risk = data['Genetic_Risk']
    Air_Pollution = data['Air_Pollution']
    Alcohol_Use = data['Alcohol_Use']
    Smoking = data['Smoking']
    Obesity_Level = data['Obesity_Level']
    Cancer_Type = data['Cancer_Type']
    Cancer_Stage = data['Cancer_Stage']
    Treatment_Cost_USD = data['Treatment_Cost_USD']
    Survival_Years = data['Survival_Years']

    # Prepare data for prediction
    features = [[
        Age, Gender, Country_Region, Year, Genetic_Risk, Air_Pollution,
        Alcohol_Use, Smoking, Obesity_Level, Cancer_Type, Cancer_Stage,
        Treatment_Cost_USD, Survival_Years
    ]]

    # Predict
    prediction = classifier.predict(features)
    
    # If your model uses encoded classes (like 0, 1, 2), map them to readable labels
    risk_labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}

    predicted_class = prediction[0]
    prediction_label = risk_labels.get(predicted_class, "Unknown")

    return {'prediction': prediction_label}


# 5. Run the API with uvicorn
#    Will run on http://127.0.0.1:8000
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
    
#uvicorn app:app --reload