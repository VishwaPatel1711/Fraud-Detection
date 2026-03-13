import pickle
from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# 📌 Load the scaled dataset
scaled_data = pd.read_csv("scaled_features.csv")

# 📌 Features and target (WITHOUT splitting)
X = scaled_data.drop(columns=["isFraud"])
y = scaled_data["isFraud"]

# 📌 Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 📌 Save the trained model
with open("fraud_detection_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ Model trained successfully and saved as 'fraud_detection_model.pkl'!")