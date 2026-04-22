# Experiment 03: Inferential Statistics

import os
import pandas as pd
import numpy as np
from scipy import stats

# -------------------------------
# 1. LOAD DATASET
# -------------------------------
dataset_candidates = [
    "exp3_RelianceDataMart.xlsx",
    "exp3_Pre_Post_Score.xlsx",
    "DATA-CLEANING-EXT2-DATASET.csv",
]

dataset_path = next((p for p in dataset_candidates if os.path.exists(p)), None)

if not dataset_path:
    raise FileNotFoundError("No dataset found.")

if dataset_path.endswith(".xlsx"):
    df = pd.read_excel(dataset_path)
else:
    df = pd.read_csv(dataset_path)

print("Dataset used:", dataset_path)

print("\n--- DATASET INFO ---")
print(df.head())
print(df.info())

# -------------------------------
# 2. IDENTIFY COLUMNS
# -------------------------------
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns

if len(num_cols) == 0:
    raise ValueError("No numeric columns found")

col1 = num_cols[0]
col2 = num_cols[1] if len(num_cols) > 1 else col1

print("\nNumeric columns used:", col1, col2)

# -------------------------------
# 3. CLEAN DATA
# -------------------------------
df = df.dropna()

x1 = df[col1]
x2 = df[col2]

# -------------------------------
# 4. Z-TEST (Proper version)
# -------------------------------
print("\n----- Z-TEST -----")

population_mean = 50   # assumed population mean (IMPORTANT FIX)
sample_mean = np.mean(x1)
sample_std = np.std(x1, ddof=1)
n = len(x1)

z_score = (sample_mean - population_mean) / (sample_std / np.sqrt(n))

print("Sample Mean:", sample_mean)
print("Population Mean:", population_mean)
print("Z-score:", z_score)

# -------------------------------
# 5. ONE SAMPLE T-TEST
# -------------------------------
print("\n----- ONE SAMPLE T-TEST -----")

t_stat, p_value = stats.ttest_1samp(x2, x2.mean())

print("T-statistic:", t_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# -------------------------------
# 6. INDEPENDENT T-TEST
# -------------------------------
print("\n----- INDEPENDENT T-TEST -----")

median = x2.median()

group1 = x2[x2 >= median]
group2 = x2[x2 < median]

t_stat2, p_value2 = stats.ttest_ind(group1, group2)

print("T-statistic:", t_stat2)
print("P-value:", p_value2)

if p_value2 < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# -------------------------------
# 7. PAIRED T-TEST (SIMULATED EXAMPLE)
# -------------------------------
print("\n----- PAIRED T-TEST -----")

before = np.array([10, 12, 14, 15, 16])
after  = np.array([12, 15, 16, 18, 20])

t_stat3, p_value3 = stats.ttest_rel(before, after)

print("T-statistic:", t_stat3)
print("P-value:", p_value3)

if p_value3 < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# -------------------------------
print("\nInferential Statistics Completed Successfully")