# 💰 Loan Status Prediction

---

## 📘 Overview

The Loan Status Prediction project automates loan approval decisions based on applicant data.
It predicts whether a loan should be **Approved** or **Rejected** using financial and demographic indicators.

---

## 🧩 Features

-   Binary classification model (`Approved` / `Rejected`)
-   Full ML pipeline tracked with **MLflow**
-   Deployed with **FastAPI**
-   Fully containerized using **Docker**

---

## 🧠 Dataset

-   **File:** `loan_approval_dataset.csv`
-   **Features:**
    -   `no_of_dependents`, `education`, `self_employed`, `income_annum`
    -   `loan_amount`, `loan_term`, `cibil_score`
    -   `residential_assets_value`, `commercial_assets_value`
    -   `luxury_assets_value`, `bank_asset_value`
-   **Target Variable:** `loan_status` → (`Approved`, `Rejected`)

---

## ⚙️ Model Development

-   **Models used:** Logistic Regression, Decision Tree, Random Forest
-   **Best Model:** Random Forest Classifier
-   **Accuracy:** 97%
-   **Tracking:** All experiments tracked using **MLflow**

---

## 📂 Directory Structure
Loan_status/ 
    │
    ├── app.py 
    ├── loan_status_DT_model.py 
    ├── loan_status_LR_model.py 
    ├── loan_status_RF_model.py 
    ├── loan_status_notebook.ipynb 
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
    docker build -t e2e_loan_status_docker_deployment .
    ```

2.  **Run the Docker Container:**
    ```bash
    docker run --name cont_app_1 -p 8000:8000 e2e_loan_status_docker_deployment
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
    python app.py
    ```

The application will be accessible at `http://127.0.0.1:8000`.

### 3. MLflow Model Serving (Testing)

This method serves the model directly from the MLflow artifact registry, which is useful for testing the model artifact itself.

```bash
# Example command using the specific run artifact
mlflow models serve -m "file:///C:/Users/Asus/Desktop/End_2_End_project/Loan_status/mlruns/574766458866121880/85c1206b4a1e4bef91b88a9698a6151f/artifacts/RandomForestClassifier/without-imbalance" --port 8000 --env-manager=local
```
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
  "no_of_dependents": 2,
  "education": 1,
  "self_employed": 0,
  "income_annum": 9600000,
  "loan_amount": 29900000,
  "loan_term": 12,
  "cibil_score": 778,
  "residential_assets_value": 2400000,
  "commercial_assets_value": 17600000,
  "luxury_assets_value": 22700000,
  "bank_asset_value": 8000000
}
```
### Example Response (FastAPI)
```bash
{
  "prediction": "Approved"
}
```

### (MLflow Only) Sample Input JSON
Note: If testing the model served directly with mlflow models serve, the input format is different (dataframe_split):
```bash
{
    "dataframe_split": {
        "columns": [
            " no_of_dependents",
            " education",
            " self_employed",
            " income_annum",
            " loan_amount",
            " loan_term",
            " cibil_score",
            " residential_assets_value",
            " commercial_assets_value",
            " luxury_assets_value",
            " bank_asset_value"
        ],
        "data": [
            [
                2,
                1,
                0,
                9600000,
                29900000,
                12,
                778,
                2400000,
                17600000,
                22700000,
                8000000
            ],
            [
                0,
                0,
                1,
                4100000,
                12200000,
                8,
                417,
                2700000,
                2200000,
                8800000,
                3300000
            ]
        ]
    }
}
```
