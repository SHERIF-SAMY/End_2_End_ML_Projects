# 🧬 Cancer Patients Prediction

---

## 📘 Overview

This project predicts the severity level of cancer (**Low**, **Medium**, **High**) based on patient demographics, environmental conditions, and health factors.
It demonstrates a full MLOps pipeline — from preprocessing to **MLflow** tracking, **FastAPI** serving, and **Docker** deployment.

---

## 🧩 Features

-   Multi-class classification (`Low`, `Medium`, `High`)
-   End-to-end MLflow tracking
-   FastAPI deployment with JSON input validation
-   Docker containerization for production

---

## 🧠 Dataset

-   **File:** `global_cancer_patients_2015_2024.csv`
-   **Features include:**
    -   `Age`, `Gender`, `Country_Region`, `Year`
    -   `Genetic_Risk`, `Air_Pollution`, `Alcohol_Use`, `Smoking`, `Obesity_Level`
    -   `Cancer_Type`, `Cancer_Stage`, `Treatment_Cost_USD`, `Survival_Years`
-   **Target Variable:** `Cancer Severity Level` → (`Low`, `Medium`, `High`)

---

## ⚙️ Model Development

-   **Models used:** Logistic Regression, Decision Tree, Random Forest
-   **Best Model:** Logistic Regression
-   **Accuracy:** 90%+
-   **Tracking:** All experiments tracked using **MLflow**

---

## 📂 Directory Structure

Cancer_patients/ 
    │ 
    ├── app.py 
    ├── cancer_DT.py 
    ├── cancer_LR.py 
    ├── cancer_RF.py 
    ├── cancer_patients_notebook.ipynb 
    ├── model.pkl 
    ├── requirements.txt 
    ├── Dockerfile 
    ├── mlruns/ 
    └── test_best_model_before_pridiction.ipynb


---

## 🚀 Running the Application

There are three primary ways to run this project.

### 1. (Recommended) Docker Deployment

This method runs the fully containerized FastAPI application.

1.  **Build the Docker Image:**
    ```bash
    docker build -t e2e_cancer_patients_docker_deployment .
    ```

2.  **Run the Docker Container:**
    ```bash
    docker run --name cont_cancer_app_1 -p 8000:8000 e2e_cancer_patients_docker_deployment
    ```

The application will be accessible at `http://127.0.0.1:8000`.

### 2. FastAPI (Local Development)

This method runs the FastAPI server directly on your local machine.

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the App:**
    ```bash
    uvicorn app:app --reload
    ```

The application will be accessible at `http://127.0.0.1:8000`.

### 3. MLflow Model Serving (Testing)

This method serves the model directly from the MLflow artifact registry, which is useful for testing the model artifact itself.

```bash
# Example command using the specific run artifact
mlflow models serve -m "file:///C:/Users/Asus/Desktop/End_2_End_project/Cancer_patients/mlruns/689551250550239592/cef870e8a70f4cc78439f574c18337ac/artifacts/LogisticRegression/without-imbalance" --port 8000 --env-manager=local

# or can you test from this notebook
- test_best_model_before_prodiction.ipynb


## 🧪 Testing the API
Once the application is running (via Docker or FastAPI), you can send requests to the prediction endpoint.

Endpoint: POST /predict

URL: `http://127.0.0.1:8000/predict`

### Sample Request (FastAPI)
Send this JSON payload with your request:
```bash
{
  "Age": 55,
  "Gender": 1,
  "Country_Region": 3,
  "Year": 2024,
  "Genetic_Risk": 0.7,
  "Air_Pollution": 45.2,
  "Alcohol_Use": 0.3,
  "Smoking": 0.8,
  "Obesity_Level": 0.5,
  "Cancer_Type": 2,
  "Cancer_Stage": 3,
  "Treatment_Cost_USD": 150000.0,
  "Survival_Years": 4.5
}
```
### Example Response (FastAPI)
```bash
{
  "prediction": "Medium"
}
```

### (MLflow Only) Sample Input JSON
Note: If testing the model served directly with mlflow models serve, the input format is different (dataframe_split):
```bash
{
    "dataframe_split": {
        "columns": [
            "Age",
            "Gender",
            "Country_Region",
            "Year",
            "Genetic_Risk",
            "Air_Pollution",
            "Alcohol_Use",
            "Smoking",
            "Obesity_Level",
            "Cancer_Type",
            "Cancer_Stage",
            "Treatment_Cost_USD",
            "Survival_Years"
        ],
        "data": [
            [71, 2, 2, 2021, 6.4, 2.8, 9.5, 0.9, 8.7, 1, 3, 62913.44, 5.9],
            [34, 2, 0, 2021, 1.3, 4.5, 3.7, 3.9, 6.3, 2, 0, 12573.41, 4.7],
            [80, 2, 1, 2023, 7.4, 7.9, 2.4, 4.7, 0.1, 0, 2, 6984.33, 7.1],
            [40, 2, 2, 2015, 1.7, 2.9, 4.8, 3.5, 2.7, 3, 1, 67446.25, 1.6]
        ]
    }
}
```
