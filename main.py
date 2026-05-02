# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. CREATE REALISTIC DATASET
# -----------------------------
np.random.seed(42)

area = np.random.randint(500, 5000, 1000)
bedrooms = np.random.randint(1, 6, 1000)
bathrooms = np.random.randint(1, 4, 1000)
floors = np.random.randint(1, 3, 1000)
age = np.random.randint(0, 30, 1000)

# Realistic price formula (IMPORTANT FIX)
price = (
    area * 3000 +
    bedrooms * 500000 +
    bathrooms * 300000 +
    floors * 200000 -
    age * 10000 +
    np.random.randint(-500000, 500000, 1000)
)

data = pd.DataFrame({
    'area': area,
    'bedrooms': bedrooms,
    'bathrooms': bathrooms,
    'floors': floors,
    'age': age,
    'price': price
})

print("\nDataset Preview:")
print(data.head())

# Save dataset
data.to_csv("data/housing_data.csv", index=False)

# -----------------------------
# 2. EDA (GRAPHS)
# -----------------------------
sns.pairplot(data)
plt.savefig("images/pairplot.png")
plt.close()

sns.heatmap(data.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.close()

# -----------------------------
# 3. FEATURES & TARGET
# -----------------------------
X = data.drop('price', axis=1)
y = data['price']

# -----------------------------
# 4. TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5. TRAIN MODELS
# -----------------------------
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100, random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# -----------------------------
# 6. PREDICTIONS
# -----------------------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# -----------------------------
# 7. EVALUATION FUNCTION
# -----------------------------
def evaluate(y_test, pred, name):
    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_test, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
    print("R2:", r2_score(y_test, pred))

evaluate(y_test, lr_pred, "Linear Regression")
evaluate(y_test, rf_pred, "Random Forest")

# -----------------------------
# 8. VISUALIZATION
# -----------------------------
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted (Random Forest)")
plt.savefig("images/actual_vs_predicted.png")
plt.close()

# -----------------------------
# 9. SAMPLE PREDICTION (FIXED)
# -----------------------------
sample = pd.DataFrame({
    'area': [2000],
    'bedrooms': [3],
    'bathrooms': [2],
    'floors': [2],
    'age': [10]
})

prediction = rf.predict(sample)

print("\nSample House Prediction:")
print("Predicted Price: ₹", round(prediction[0], 2))

# -----------------------------
# 10. SAVE MODEL
# -----------------------------
joblib.dump(rf, "models/house_price_model.pkl")

print("\n✅ Project Completed Successfully!")