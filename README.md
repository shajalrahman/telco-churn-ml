# Telco Customer Churn Prediction (End-to-End ML Pipeline)

## Overview
This project builds a complete, production-style machine learning pipeline to predict customer churn for a telecom company using the enhanced Excel dataset.

## Project Structure
- data/Telco_customer_churn.xlsx
- notebooks/01_EDA.ipynb
- notebooks/02_preprocessing.ipynb
- notebooks/03_modeling.ipynb
- src/preprocess.py
- models/telco_churn_best_model.joblib
- requirements.txt

## Dataset
Target: Churn_Value (1 = churn, 0 = no churn)

Leakage columns removed:
- Churn_Label, Churn_Score, CLTV, Churn_Reason

Irrelevant columns removed:
- CustomerID, Lat_Long, Latitude, Longitude, City, State, Zip_Code, Country

## Preprocessing
- Clean column names
- Drop leakage and irrelevant fields
- Convert Total_Charges to numeric
- Numeric pipeline: imputation + scaling
- Categorical pipeline: imputation + OneHotEncoder
- Combined using ColumnTransformer

## Models Trained
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM

Metric: ROC-AUC

## How to Run
conda create -n churn-env python=3.10 -y
conda activate churn-env
pip install -r requirements.txt
jupyter notebook

Run notebooks:
1. 01_EDA.ipynb
2. 02_preprocessing.ipynb
3. 03_modeling.ipynb
