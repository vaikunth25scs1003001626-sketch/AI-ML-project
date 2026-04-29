import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from xgboost import XGBRegressor

# Load dataset
df = pd.read_csv("V:/water_potability.csv")

print("\nDataset Loaded!\n")

# Fill missing values
df.fillna(df.median(), inplace=True)

#Add realistic Year feature (trend banane ke liye)
df['Year'] = np.linspace(2018, 2022, len(df))

# Features & target
X = df.drop("Potability", axis=1)
y = df["Potability"]

# Train-test split (better split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Improved XGBoost Model (tuned)
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42
)

print("\nTraining Model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMAE:", mae)
print("R2 Score:", r2)

#GRAPH 1: Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()

#FUTURE PREDICTION
avg_values = X.mean()

future_data = pd.DataFrame([avg_values, avg_values])
future_data['Year'] = [2026, 2027]

future_scaled = scaler.transform(future_data)
future_pred = model.predict(future_scaled)

print("\nFuture Predictions:")
print("2026:", future_pred[0])
print("2027:", future_pred[1])

#GRAPH 2: Future Trend
years = [2026, 2027]

plt.figure()
plt.plot(years, future_pred, marker='o')
plt.xlabel("Year")
plt.ylabel("Pollution Level")
plt.title("Future Pollution Trend")
plt.show()

#GRAPH 3: Feature Importance (Top 8 clean)
importances = model.feature_importances_
features = X.columns

feature_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(8)



pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

plt.figure()
plt.barh(feature_df['Feature'], feature_df['Importance'])
plt.title("Top Features Affecting Pollution")
plt.show()

print("\nMODEL READY ")