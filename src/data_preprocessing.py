import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset Load Karo
df = pd.read_csv("cleaned_dataset.csv")

# ✅ Dataset Ki Basic Information Check Karo
print("Dataset Shape:", df.shape)
print("Columns:", df.columns)
print(df.info())
print(df.describe())  # Numerical summary check karo

# ✅ Missing Values Check Karo
print("Missing Values in Dataset:")
print(df.isnull().sum())

# ✅ Fraud vs Non-Fraud Transactions Ka Count
plt.figure(figsize=(6,4))
sns.countplot(x='isFraud', data=df)
plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Fraud (1) vs Non-Fraud (0)")
plt.ylabel("Count")
plt.show()

# ✅ Fraud vs Non-Fraud Amount Distribution
plt.figure(figsize=(8,5))
sns.boxplot(x='isFraud', y='amount', data=df)
plt.yscale("log")  # Amount range zyada ho sakta hai, isliye log scale use karte hain
plt.title("Transaction Amount Distribution by Fraud")
plt.xlabel("Fraud (1) vs Non-Fraud (0)")
plt.ylabel("Transaction Amount (Log Scale)")
plt.show()


#print(df.dtypes)  # Saare columns ke data types check karo

df = df.apply(pd.to_numeric, errors='coerce') 
df.fillna(0, inplace=True)  # Missing values ko 0 se replace kar do

print(df.dtypes)
# ✅ Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()