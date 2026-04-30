import pandas as pd
import sqlite3
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import time
import datetime
import pickle

# Load the sales dataset from a public GitHub repository into a Pandas DataFrame

url = "https://raw.githubusercontent.com/ipratibhagupta9-lang/sales-data-analysis/refs/heads/main/sales_data.csv"
data = pd.read_csv(url)

# Convert 'Date' column from string to datetime
data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d', errors='coerce')

#  Remove duplicate rows
data = data.drop_duplicates()

#check for missing values
print(data.isnull().sum())

# check for outliers
print(data[['Quantity', 'Price', 'Total_Sales']].describe())


#Sort by Date
data = data.sort_values(by='Date')

# Saving cleaned dataset
data.to_csv("cleaned_sales_data.csv", index=False)

# Connect to SQLite database (creates file if it doesn't exist)
conn = sqlite3.connect("sales_data.db")

# Save the DataFrame to a table named 'sales'
data.to_sql("sales", conn, if_exists='replace', index=False)

# Verify that data is stored correctly
print("First 10 rows from the SQLite database:")
print(pd.read_sql("SELECT * FROM sales LIMIT 10", conn))

# feature engineering
# Extract useful features from Date
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day

# Drop original Date column
data = data.drop('Date', axis=1)

# Convert categorical columns into numeric using one-hot encoding
data = pd.get_dummies(data, drop_first=True)

#split the features
X = data.drop('Total_Sales', axis=1)
y = data['Total_Sales']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#using linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# STEP 8: MODEL OPTIMIZATION
# -----------------------------

# NOTE: Linear Regression has limited hyperparameters,
# so we simulate optimization using normalization option

param_grid = {
    'fit_intercept': [True, False],
    'positive': [True, False]
}

grid = GridSearchCV(LinearRegression(), param_grid, cv=5)

# Measure training time for optimized model
start_time = time.time()
grid.fit(X_train, y_train)
end_time = time.time()

print("\nOptimized Model Training Time:", end_time - start_time)

# Best model
best_model = grid.best_estimator_
print("Best Parameters:", grid.best_params_)

# Predictions with optimized model
y_pred_opt = best_model.predict(X_test)

# Evaluation of optimized model
print("\nOptimized Model Evaluation:")
print("MAE:", mean_absolute_error(y_test, y_pred_opt))
print("MSE:", mean_squared_error(y_test, y_pred_opt))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_opt)))
print("R2 Score:", r2_score(y_test, y_pred_opt))

# -----------------------------
# STEP 9: SCALABILITY TESTING
# -----------------------------

# Simulate larger dataset (5x bigger)
big_data = pd.concat([data]*5, ignore_index=True)

X_big = big_data.drop('Total_Sales', axis=1)
y_big = big_data['Total_Sales']

X_train_big, X_test_big, y_train_big, y_test_big = train_test_split(
    X_big, y_big, test_size=0.2, random_state=42
)

# Measure training time on large dataset
start_time = time.time()
best_model.fit(X_train_big, y_train_big)
end_time = time.time()

print("\nTraining Time on Large Dataset:", end_time - start_time)

# Measure prediction time
start_time = time.time()
best_model.predict(X_test_big)
end_time = time.time()

print("Prediction Time on Large Dataset:", end_time - start_time)


timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

data.to_csv(f"data_version_{timestamp}.csv", index=False)


# ==============================
# MODEL VERSIONING
# ==============================
with open(f"model_version_{timestamp}.pkl", "wb") as f:
    pickle.dump(best_model, f)


# ==============================
# MONITORING + DRIFT DETECTION
# ==============================

# Baseline performance
baseline_rmse = rmse

# Simulate new incoming data
new_data = X_test.copy() + np.random.normal(0, 2, X_test.shape)

# Predictions on new data
new_predictions = best_model.predict(new_data)

# Simulate actual values
y_new_actual = y_test.copy()

# New performance
new_rmse = np.sqrt(mean_squared_error(y_new_actual, new_predictions))

# Drift detection
train_mean = X_train.mean().mean()
new_mean = new_data.mean().mean()

if abs(train_mean - new_mean) > 5:
    print("ALERT: Data Drift Detected")

# Performance monitoring alert
if new_rmse > baseline_rmse * 1.2:
    print("ALERT: Model Performance Degraded")