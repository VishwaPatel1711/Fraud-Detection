import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset Load Karo
df = pd.read_csv("cleaned_dataset.csv")

# Dataset Info
print(df.info())
print(df.describe())

import seaborn as sns
import matplotlib.pyplot as plt

# "type" column ke hisaab se "isFraud" ka mean calculate karo
fraud_rate_by_type = df.groupby("type")["isFraud"].mean().reset_index()

# Correct barplot
sns.barplot(x="type", y="isFraud", data=fraud_rate_by_type)
plt.title("Transaction Type vs Fraud Probability")
plt.xticks(rotation=45)  # Labels ko rotate karo taaki clearly dikhein
plt.show()

# Fraud vs Non-Fraud Distribution
#plt.figure(figsize=(6,4))
#sns.countplot(x='isFraud', data=df)
#plt.title("Fraud vs Non-Fraud Transactions")
#plt.show()

# Transaction Type vs Fraud
plt.figure(figsize=(8,5))
sns.barplot(x="type", y="isFraud", data=df)
plt.title("CASH_OUT vs Fraud Probability")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()