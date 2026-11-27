import pandas as pd

# Load Dataset
df = pd.read_csv("Housing.csv")

# Display first 5 rows
print(df.head())

# 1. Dataset information
print(df.info())

# 2. Statistical description
print(df.describe())

# 3. Dataset shape
print(df.shape)

# Display all column names
print(df.columns)

# Check missing values
print(df.isnull().sum())


# Input features
# Select all input features
X = df.drop('price', axis=1)

# Convert categorical columns into numeric
X = pd.get_dummies(X, drop_first=True)

y = df['price']

print("Updated Features:")
print(X.head())
print("Total Features:", X.shape[1])

# Target variable
y = df['price']

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.linear_model import LinearRegression

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# Predict house prices
y_pred = model.predict(X_test)

# Display first 5 predictions
print("Predicted House Prices:")
print(y_pred[:5])

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


import matplotlib.pyplot as plt

# Actual vs Predicted Graph
plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.show()

# Compare Actual and Predicted Prices

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices:")
print(comparison.head(10))

# New House Price Prediction

print("\nEnter New House Details")

new_house = {
    "area": int(input("Enter Area: ")),
    "bedrooms": int(input("Enter Bedrooms: ")),
    "bathrooms": int(input("Enter Bathrooms: ")),
    "stories": int(input("Enter Stories: ")),
    "mainroad": input("Main Road (yes/no): "),
    "guestroom": input("Guest Room (yes/no): "),
    "basement": input("Basement (yes/no): "),
    "hotwaterheating": input("Hot Water Heating (yes/no): "),
    "airconditioning": input("Air Conditioning (yes/no): "),
    "parking": int(input("Enter Parking: ")),
    "prefarea": input("Preferred Area (yes/no): "),
    "furnishingstatus": input(
        "Furnishing (furnished/semi-furnished/unfurnished): "
    )
}

new_house_df = pd.DataFrame([new_house])

# Encode new house using the original dataset categories
combined = pd.concat(
    [df.drop(columns=["price"]), new_house_df],
    ignore_index=True
)

combined_encoded = pd.get_dummies(combined, drop_first=True)

new_house_encoded = combined_encoded.tail(1).reindex(
    columns=X.columns, fill_value=0
)

# Predict price
new_price = model.predict(new_house_encoded)

print("\nPredicted House Price:", new_price[0])

import joblib

# Save trained model
joblib.dump(
    (model, X.columns.tolist()),
    "house_price_model.pkl"
)

print("Model Saved Successfully!")