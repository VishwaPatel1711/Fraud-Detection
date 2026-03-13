import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 📌 Load the trained model
with open("fraud_detection_model.pkl", "rb") as file:
    model = pickle.load(file)

# ✅ Check if model is properly loaded
if not hasattr(model, "predict"):
    raise AttributeError("❌ Loaded model does not have a 'predict' method. Check if it's properly saved!")

# 📌 Load scaled dataset for evaluation
scaled_data = pd.read_csv("scaled_features.csv")

# 📌 Features and target (NO SPLITTING)
X = scaled_data.drop(columns=["isFraud"])
y = scaled_data["isFraud"]

# 📌 Model Predictions
y_pred = model.predict(X)

# 📌 Evaluate model performance
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, zero_division=1)
recall = recall_score(y, y_pred, zero_division=1)
f1 = f1_score(y, y_pred, zero_division=1)
conf_matrix = confusion_matrix(y, y_pred)

# 📊 Print results
print("✅ Model Evaluation Completed!")
print(f"📊 Accuracy: {accuracy:.4f}")
print(f"🎯 Precision: {precision:.4f}")
print(f"🔄 Recall: {recall:.4f}")
print(f"📢 F1 Score: {f1:.4f}")
print("📌 Confusion Matrix:")
print(conf_matrix)