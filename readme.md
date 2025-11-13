# 🏦 Loan Approval Prediction API

A **FastAPI-based machine learning service** for predicting loan approvals using an optimized **XGBoost model** trained on a real-world loan dataset.

---

## 🚀 How to Run Locally (FastAPI)

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Start the API

```bash
uvicorn main:app --reload
```

### 3️⃣ Open the API docs

Open your browser and go to:
👉 [http://localhost:8000/docs](http://localhost:8000/docs)

---

## ⚡ API Endpoints

### 🔹 1. Root Endpoint

**GET /**
Returns basic API information and status.
Example:

```bash
curl http://localhost:8000/
```

---

### 🔹 2. Health Check

**GET /health**
Checks whether the API and model are loaded correctly.
Example:

```bash
curl http://localhost:8000/health
```

---

### 🔹 3. Loan Prediction

**POST /predict**
Predicts loan approval for a single applicant.

#### 📤 Request Body:

```json
{
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 1700000
}
```

#### 📥 Response:

```json
{
  "prediction": 1,
  "prediction_label": "Approved",
  "probability": 0.95,
  "input_data": {...}
}
```

---

## 🐳 Run with Docker

### Build the Docker image

```bash
docker build -t loan-approval-api .
```

### Run the container

```bash
docker run -d -p 8000:8000 --name loan_api loan-approval-api
```

Then open [http://localhost:8000/docs](http://localhost:8000/docs) to test your API in Swagger UI.

---

## 🧠 Sample JSONs for Testing

```json
[
  {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 1700000
  },
  {
    "no_of_dependents": 5,
    "education": "Not Graduate",
    "self_employed": "Yes",
    "income_annum": 300000,
    "loan_term": 20,
    "cibil_score": 400,
    "residential_assets_value": 100000,
    "commercial_assets_value": 50000
  },
  {
    "no_of_dependents": 1,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 5000000,
    "loan_term": 10,
    "cibil_score": 750,
    "residential_assets_value": 5000000,
    "commercial_assets_value": 2000000
  }
]
```

---

## 📊 Project Details

### 🧾 Dataset Overview

* **Total records:** 4,269
* **Total features:** 13
* **Target variable:** `loan_status`
* **Categorical columns:** `no_of_dependents`, `education`, `self_employed`, `loan_term`, `loan_status`
* **Continuous columns:** Remaining numeric features
* **Missing values:** None

### 🔍 Key Insights

* Strong correlation between `cibil_score` and loan approval.
* Detected multicollinearity among `income_annum`, `loan_amount`, `luxury_assets_value`, and `bank_asset_value`.
* Retained weaker categorical predictors (`education`, `self_employed`) for testing.
* Slight imbalance in target variable (**62% approved**, **38% rejected**).
* Outliers handled using **capping**.

---

## 🧩 Data Preprocessing Steps

* Removed irrelevant identifier columns.
* Applied **Label Encoding** to categorical columns.
* Analyzed correlation using:

  * Pearson (numeric-numeric)
  * Chi-square / Cramér’s V (categorical-categorical)
  * Kendall / Spearman (categorical-numeric)
* Removed highly correlated features:

  * `loan_amount`
  * `luxury_assets_value`
  * `bank_asset_value`
* Scaled continuous data using **MinMaxScaler**.

---

## 🧠 Model Training

Two models were compared:

* **Logistic Regression**
* **XGBoost**

After **Grid Search**, **Random Search**, and **default tuning**,
the **XGBoost model** achieved **95.6% accuracy**.

### 🏆 Best XGBoost Parameters

```json
{
    "subsample": 0.6,
    "reg_lambda": 3,
    "reg_alpha": 0.1,
    "n_estimators": 200,
    "min_child_weight": 1,
    "max_depth": 8,
    "learning_rate": 0.1,
    "gamma": 0.1,
    "colsample_bytree": 0.8
}
```

---

## 🧰 Tech Stack

* **FastAPI** – for serving predictions
* **XGBoost** – main ML model
* **Scikit-learn** – preprocessing and evaluation
* **MLflow** – for experiment tracking
* **Docker** – for containerized deployment

