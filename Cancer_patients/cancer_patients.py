from pydantic import BaseModel
# 2. Class which describes Bank Notes measurements
class Cancer_Patients(BaseModel):
    Age: int
    Gender: int
    Country_Region: int
    Year: int
    Genetic_Risk: float
    Air_Pollution: float
    Alcohol_Use: float
    Smoking: float
    Obesity_Level: float
    Cancer_Type: int
    Cancer_Stage: int
    Treatment_Cost_USD: float
    Survival_Years: float