# 1. Library imports
import uvicorn
from fastapi import FastAPI
from loan_status import LoanStatus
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
def predict_banknote(data: LoanStatus):
    data = data.dict()
    data = {k.strip(): v for k, v in data.items()}  # <-- Fix keys

    no_of_dependents = data['no_of_dependents']
    education = data['education']
    self_employed = data['self_employed']
    income_annum = data['income_annum']
    loan_amount = data['loan_amount']
    loan_term = data['loan_term']
    cibil_score = data['cibil_score']
    residential_assets_value = data['residential_assets_value']
    commercial_assets_value = data['commercial_assets_value']
    luxury_assets_value = data['luxury_assets_value']
    bank_asset_value = data['bank_asset_value']

    prediction = classifier.predict([[no_of_dependents, education, self_employed,
                                      income_annum, loan_amount, loan_term, cibil_score,
                                      residential_assets_value, commercial_assets_value,
                                      luxury_assets_value, bank_asset_value]])

    prediction = "Approved" if prediction[0] > 0.5 else "Rejected"
    return {'prediction': prediction}

# 5. Run the API with uvicorn
#    Will run on http://127.0.0.1:8000
# if __name__ == '__main__':
#     uvicorn.run(app, host='127.0.0.1', port=8000)
    
#uvicorn app:app --reload