# Customer Churn Prediction

## Overview
An end-to-end machine learning project predicting customer churn for a telecom company using the IBM Telco Customer Churn dataset. The goal is to identify customers likely to leave so the business can take proactive retention action.

## Problem Statement
Customer churn is one of the biggest challenges for telecom companies. Acquiring a new customer costs 5x more than retaining an existing one. This project builds a classification model to predict which customers are at risk of churning.

## Dataset
- **Source:** IBM Telco Customer Churn — Kaggle
- **Size:** 7,043 rows, 21 columns
- **Target:** Churn (Yes/No)

## Key Findings from EDA
- Only **26.5%** of customers churned — imbalanced dataset
- Customers on **month-to-month contracts** churn the most
- **Electronic check** payment method has highest churn rate
- **Fiber optic** internet users churn more than DSL users
- Churned customers have **lower tenure** and **higher monthly charges**

## Steps Performed
- Exploratory Data Analysis (EDA) with visualizations
- Fixed TotalCharges data type issue
- Handled missing values
- Binary encoding for Yes/No columns
- One-hot encoding for Contract, PaymentMethod, InternetService
- StandardScaler for numeric features
- Handled class imbalance using class_weight='balanced'

## Models & Results

| Model | Accuracy | Churn Recall |
|-------|----------|--------------|
| Logistic Regression | 80.41% | 0.56 |
| Random Forest | 78.78% | 0.50 |
| KNN | 76.86% | - |
| Logistic Regression (Balanced) | 74.00% | **0.78** |

**Best Model:** Logistic Regression with class balancing — catches 78% of actual churners which is the most important metric for this business problem.

## Why Recall Matters More Than Accuracy
Missing a churner = losing a customer forever. Predicting false churn = unnecessary discount. The cost of missing real churners is higher, so recall on class 1 is prioritized over overall accuracy.

## Libraries Used
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

## How to Run
1. Clone this repository
2. Install requirements: `pip install pandas numpy matplotlib seaborn scikit-learn`
3. Open `customer_churn_prediction.ipynb` in Jupyter
4. Run all cells
