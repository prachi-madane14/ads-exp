#Experiment 1  –  Explore the descriptive statistics on the given dataset
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("exp1_bmi.csv")

# Display first 5 rows
print("First 5 rows:\n", df.head())

# Select numerical columns
num_cols = ['Height', 'Weight', 'Age', 'bmi']

# Mean
print("\nMean:\n", df[num_cols].mean())

# Median
print("\nMedian:\n", df[num_cols].median())

# Mode
print("\nMode:\n", df[num_cols].mode().iloc[0])  # cleaner output

# Variance
print("\nVariance:\n", df[num_cols].var())

# Standard Deviation
print("\nStandard Deviation:\n", df[num_cols].std())

# Range
print("\nRange:\n", df[num_cols].max() - df[num_cols].min())

# Quartiles
Q1 = df[num_cols].quantile(0.25)
Q2 = df[num_cols].quantile(0.50)
Q3 = df[num_cols].quantile(0.75)

print("\nQ1:\n", Q1)
print("\nQ2 (Median):\n", Q2)
print("\nQ3:\n", Q3)

# IQR
IQR = Q3 - Q1
print("\nIQR:\n", IQR)

# Skewness
print("\nSkewness:\n", df[num_cols].skew())

# Kurtosis
print("\nKurtosis:\n", df[num_cols].kurt())

# Boxplot
df[num_cols].boxplot()
plt.title("Boxplot of Height, Weight, Age, and BMI")
plt.ylabel("Values")
plt.show()