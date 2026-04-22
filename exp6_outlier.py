#Experiment 6  –  Identify and deal with Outliers on the given dataset and evaluate the performance

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("exp5_50_Startups.csv")

print("\n--- Dataset ---")
print(df.head())

# -----------------------------
# Boxplot BEFORE OUTLIERS
# -----------------------------
plt.figure()
sns.boxplot(data=df[['R&D Spend', 'Administration', 'Marketing Spend', 'Profit']])
plt.title("Before Outlier Removal")
plt.show()

# -----------------------------
# IQR METHOD
# -----------------------------
num_cols = ['R&D Spend', 'Administration', 'Marketing Spend', 'Profit']

Q1 = df[num_cols].quantile(0.25)
Q3 = df[num_cols].quantile(0.75)
IQR = Q3 - Q1

# Remove outliers
df_clean = df[
    ~(
        (df[num_cols] < (Q1 - 1.5 * IQR)) |
        (df[num_cols] > (Q3 + 1.5 * IQR))
    ).any(axis=1)
]

print("\nOriginal Shape:", df.shape)
print("After Removing Outliers:", df_clean.shape)

# -----------------------------
# Boxplot AFTER OUTLIERS
# -----------------------------
plt.figure()
sns.boxplot(data=df_clean[num_cols])
plt.title("After Outlier Removal")
plt.show()