# main.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------
# CREATE FOLDERS
# ---------------------------
os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------
# 1. CREATE SYNTHETIC DATA
# ---------------------------
np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 3000, 200),
    "bedrooms": np.random.randint(1, 5, 200),
    "bathrooms": np.random.randint(1, 4, 200),
    "age": np.random.randint(0, 20, 200),
    "parking": np.random.randint(0, 2, 200)
})

# Price formula + noise
data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 10000 +
    data["parking"] * 20000 +
    np.random.normal(0, 50000, 200)
)

print("\nDataset Preview:\n")
print(data.head())

# ---------------------------
# 2. EDA
# ---------------------------
sns.pairplot(data)
plt.savefig("images/pairplot.png")
plt.clf()

sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.clf()

# ---------------------------
# 3. FEATURES
# ---------------------------
X = data.drop("price", axis=1)
y = data["price"]

# ---------------------------
# 4. TRAIN TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. MODELS
# ---------------------------
lr = LinearRegression()
rf = RandomForestRegressor(random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ---------------------------
# 6. PREDICTIONS
# ---------------------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# ---------------------------
# 7. EVALUATION
# ---------------------------
def evaluate(y_true, y_pred, name):
    print(f"\n{name}")
    print("MAE :", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2  :", r2_score(y_true, y_pred))

evaluate(y_test, lr_pred, "Linear Regression")
evaluate(y_test, rf_pred, "Random Forest")

# ---------------------------
# 8. BEST MODEL
# ---------------------------
lr_r2 = r2_score(y_test, lr_pred)
rf_r2 = r2_score(y_test, rf_pred)

if rf_r2 > lr_r2:
    best_model = rf
    best_name = "Random Forest"
else:
    best_model = lr
    best_name = "Linear Regression"

print(f"\nBest Model: {best_name}")

# ---------------------------
# 9. SAVE MODEL
# ---------------------------
with open("models/best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Model saved successfully!")

# ---------------------------
# 10. VISUALIZATION
# ---------------------------
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.savefig("images/prediction.png")
plt.clf()

# ---------------------------
# 11. SAMPLE PREDICTION (NO WARNING)
# ---------------------------
sample = pd.DataFrame({
    "area": [1500],
    "bedrooms": [3],
    "bathrooms": [2],
    "age": [5],
    "parking": [1]
})

predicted_price = best_model.predict(sample)

print("\nSample Input:")
print(sample)

print(f"\nPredicted Price: ₹{predicted_price[0]:,.2f}")