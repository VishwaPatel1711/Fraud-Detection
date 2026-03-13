import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split



# Load dataset (apni dataset ka naam use karo)
df = pd.read_csv("cleaned_dataset.csv")

df = df.apply(pd.to_numeric, errors='coerce') 

# Calculate correlation matrix
corr_matrix = df.corr().abs()

# Set threshold (e.g., 0.9 means features with correlation > 0.9 will be removed)
threshold = 0.9

# Select highly correlated features
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > threshold)]

# Drop correlated features
df_selected = df.drop(columns=to_drop)

print(f"Removed highly correlated features: {set(to_drop)}")


# Variance threshold (default = 0 removes features with 0 variance)
selector = VarianceThreshold(threshold=0.01)  # 1% se kam variance hatayenge
df_var = selector.fit_transform(df_selected)

# Convert back to DataFrame
df_selected = pd.DataFrame(df_var, columns=df_selected.columns[selector.get_support()])

print(f"Remaining Features after Low Variance Filter: {df_selected.shape[1]}")

# Independent (X) & target variable (y)
X = df_selected.drop(columns=["isFraud"])  # Apne target column ka naam rakho
y = df_selected["isFraud"]

# Select top 10 best features
selector = SelectKBest(score_func=chi2, k=10)
X_new = selector.fit_transform(X, y)

# Get selected features
selected_features = X.columns[selector.get_support()]
df_selected = df_selected[selected_features]

print(f"Selected Features: {list(selected_features)}")

#Define predictor (X) and target (y)
X = df[['amount', 'oldbalanceOrg', 'oldbalanceDest']]
y = df['isFraud']

# Initialize model
model = RandomForestClassifier()

# Perform Recursive Feature Elimination (RFE)
rfe = RFE(model, n_features_to_select=2)  # 2 best features select karna
X_rfe = rfe.fit_transform(X, y)

# Get selected features
selected_features = X.columns[rfe.support_]
print("Selected Features after RFE:", selected_features)

df_selected = df[['amount', 'oldbalanceOrg', 'isFraud']]  # Keep target variable
df_selected.to_csv('selected_features.csv', index=False)

print("✅ Selected features saved successfully!")

# Load selected features
df_selected = pd.read_csv('selected_features.csv')

# Initialize scaler
scaler = StandardScaler()

# Apply scaling
df_scaled = pd.DataFrame(scaler.fit_transform(df_selected.iloc[:, :-1]), columns=df_selected.columns[:-1])

# Add target variable back
df_scaled['isFraud'] = df_selected['isFraud']

# Save scaled features to a new CSV
df_scaled.to_csv('scaled_features.csv', index=False)

print("✅ Feature Scaling Done! Scaled data saved as 'scaled_features.csv'")



