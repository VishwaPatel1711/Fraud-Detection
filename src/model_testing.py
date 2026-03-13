import pickle
import numpy as np
import pandas as pd

# Load the trained model
with open("fraud_detection_model.pkl", "rb") as file:
    model = pickle.load(file)

# Feature names (Ensure these match your dataset's selected features)
feature_names = ['amount', 'oldbalanceOrg']

# Create a sample transaction (Replace with actual feature values)
sample_transaction = pd.DataFrame([[5000, 10000]], columns=feature_names)

# Predict fraud
prediction = model.predict(sample_transaction)

# Output result
if prediction[0] == 1:
    print("⚠️ Fraudulent Transaction Detected!")
else:
    print("✅ Transaction is Safe.")