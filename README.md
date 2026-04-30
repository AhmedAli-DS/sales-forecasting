# 📊 Sales Forecasting Using Machine Learning

## 🚀 Overview
This project is an end-to-end sales forecasting system built using machine learning.  
It analyzes historical sales data, trains a regression model, evaluates performance, and includes scalability testing, model versioning, and data drift monitoring.

The goal is to predict **Total Sales** based on features like product, quantity, price, region, and customer behavior.

---

## 🧠 Problem Statement
Businesses need accurate sales predictions to improve inventory planning, revenue forecasting, and decision-making.  
This project builds a machine learning pipeline to solve this problem using structured sales data.

---

## 📂 Dataset
The dataset includes the following features:
- Date
- Product
- Quantity
- Price
- Customer ID
- Region
- Total Sales (target variable)

Data is loaded from a public GitHub source and stored in a local SQLite database.

---

## ⚙️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- SQLite
- Pickle (model saving)
- Time & Datetime (performance tracking)

---

## 🔄 Project Workflow

### 1. Data Preprocessing
- Converted Date column to datetime
- Removed duplicates
- Checked missing values
- Generated summary statistics

### 2. Feature Engineering
- Extracted Year, Month, Day from Date
- Applied one-hot encoding for categorical variables

### 3. Model Training
- Used **Linear Regression**
- Split data into training and testing sets (80/20)

### 4. Model Evaluation
Performance metrics:
- MAE: ~31,562
- RMSE: ~40,800
- R² Score: ~0.84

👉 The model explains ~84% of variance in sales data.

---

## 🔧 Model Optimization
- Used GridSearchCV for hyperparameter tuning
- Tested:
  - fit_intercept
  - positive constraint

Result:
- Similar performance (model already near optimal)
- Training time measured for efficiency

---

## 📈 Scalability Testing
- Dataset scaled 5x to simulate large data
- Measured:
  - Training time
  - Prediction time

Result:
- Model remained fast and efficient even on larger datasets

---

## 💾 Model Versioning
- Saved trained model using Pickle
- Timestamp-based versioning for reproducibility

---

## 🚨 Monitoring & Drift Detection
Implemented basic monitoring system:
- Detects **data drift** by comparing feature distribution
- Detects **performance degradation** using RMSE threshold

Alerts:
- ⚠️ Data Drift Detected
- ⚠️ Model Performance Degraded

---

## 📊 Key Results
- Model Type: Linear Regression
- Accuracy (R²): ~0.84
- Fast prediction time on large dataset
- Successfully detects data drift and performance changes

---

## 📌 Key Features
- End-to-end ML pipeline
- Real-world dataset integration
- SQLite database storage
- Feature engineering from datetime
- Model optimization with GridSearchCV
- Scalability testing
- Model versioning system
- Basic ML monitoring system

---

## 🚀 How to Run
```bash
pip install -r requirements.txt
python main.py
